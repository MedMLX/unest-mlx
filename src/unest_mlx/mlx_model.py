"""Inference-only MLX graph for the MONAI renal UNesT 0.2.7 release.

Source: the bundle's scripts/networks/{unest,nest_transformer_3D}.py.
Weights stay in the original Torch layout. The public interface is channels-first
(NCDHW), as in Torch; ``medmlx_core`` converts to MLX's channels-last convolution
layout internally. Network arithmetic runs on the supplied MLX runtime; the runner
admits Metal before executing it.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from typing import TYPE_CHECKING, Literal, cast

from medmlx_core import request_tf32, require_tf32
from medmlx_core.errors import InvalidInputError
from medmlx_core.runtime import apple_gpu_generation, tf32_active
from medmlx_core.typing import MlxRuntime, NeuralRuntime

if TYPE_CHECKING:
    from mlx.core import array

from medmlx_core.instance_norm import (
    dual_instance_norm_add_act_ndhwc,
    instance_norm_affine_ndhwc,
    instance_norm_ndhwc,
    instance_norm_ndhwc_eligible,
)
from medmlx_core.layout import conv3d_weight_to_mlx, to_ncdhw, to_ndhwc
from medmlx_core.nax_conv import (
    PackActivation,
    PackedWeightCache,
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
)
from medmlx_core.small_channel_conv import small_channel_conv3d
from medmlx_core.upsample import deconv2x_ncdhw

from unest_mlx._decoder import decoder_conv

type Precision = Literal["source-fp32", "fast-fp32", "tf32", "fast-fp16"]

PRECISIONS: tuple[Precision, ...] = ("source-fp32", "fast-fp32", "tf32", "fast-fp16")

# Spatial edge from which a residual block is evaluated one convolution at a time:
# the network's 96-cubed windows at full resolution.
_STAGED_EDGE = 96


class UNesT:
    """Inference-only UNesT network: float32 NCDHW windows in, float32 NCDHW logits out.

    Calling the instance maps a ``(B, 1, 96, 96, 96)`` batch of preprocessed windows
    (CT scaled to [0, 1], see ``unest_mlx.transforms``) to ``(B, C, 96, 96, 96)`` logits.
    ``C`` is the first dimension of ``out.conv.conv.weight``: 4 for the released
    checkpoint (background, kidney cortex, medulla, pelvicalyceal system). Softmax is
    left to the caller. Window stitching lives in ``UNesTPredictor``.

    Args:
        weights: Parameter name to ``mx.array``; convert the NumPy arrays returned by
            ``validate_weights`` to MLX arrays first. They retain the original Torch
            layout: convolution weights (out, in, D, H, W),
            transposed-convolution weights (in, out, D, H, W), linear weights
            (out, in). Keys are looked up when the network runs, so a missing
            parameter raises ``KeyError`` at call time, not here.
        mx: MLX runtime from ``medmlx_core.runtime.import_mlx()``.
        precision: ``"source-fp32"`` (default, exact source-parity FP32 + 1-channel
            direct Metal stem), ``"fast-fp32"`` (FP32 + exact split-FP16 M5 NAX
            convolutions), ``"tf32"`` (M5 TF32 matmuls + NAX convolutions), or
            ``"fast-fp16"`` (FP16 NAX 3x3x3 convolutions, deconv, and transformer
            matmuls with FP32 normalization, softmax, and output logits). MLX fixes TF32
            per process, so every precision except ``"tf32"`` raises ``InvalidInputError``
            in a process that already runs TF32.
    """

    def __init__(
        self,
        weights: Mapping[str, array],
        *,
        mx: MlxRuntime,
        precision: Precision = "source-fp32",
    ) -> None:
        """Initialize the native UNesT graph with admitted weights and precision."""
        if precision not in PRECISIONS:
            raise InvalidInputError(f"Unsupported UNesT precision: {precision}")
        if precision == "tf32":
            request_tf32(True)
            require_tf32()
        elif tf32_active():
            raise InvalidInputError(
                f"precision={precision!r} needs full float32 products, but this process already "
                "runs TF32 (an earlier precision='tf32' run or MLX_ENABLE_TF32=1); "
                "start a new process"
            )
        self.weights = weights
        self.mx = mx
        self.precision = precision
        self.nn = cast(NeuralRuntime, import_module("mlx.nn"))
        self.pool = self.nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self._nax_cache = PackedWeightCache()
        self._fp16_weights: dict[str, array] = {}
        self._mlx_conv_weights: dict[tuple[str, object], array] = {}
        self._deconv_weights: dict[tuple[str, object], array] = {}
        self._decoder_weights: dict[str, array] = {}
        self._zero_biases: dict[tuple[int, object], array] = {}

    def _weight_for(self, key: str, dtype: object) -> array:
        weight = self.weights[key]
        if dtype == self.mx.float16:
            cached = self._fp16_weights.get(key)
            if cached is None:
                cached = weight.astype(self.mx.float16)
                self._fp16_weights[key] = cached
            return cached
        return weight

    def _conv_weight_mlx(self, key: str, dtype: object) -> array:
        cache_key = (key, dtype)
        cached = self._mlx_conv_weights.get(cache_key)
        if cached is None:
            cached = conv3d_weight_to_mlx(self._weight_for(key, dtype), self.mx)
            self._mlx_conv_weights[cache_key] = cached
        return cached

    def _bias_for(self, prefix: str, out_channels: int, dtype: object) -> array:
        bias_key = f"{prefix}.bias"
        if bias_key in self.weights:
            return self._weight_for(bias_key, dtype)
        cache_key = (out_channels, dtype)
        cached = self._zero_biases.get(cache_key)
        if cached is None:
            mx_dtype = self.mx.float16 if dtype == self.mx.float16 else self.mx.float32
            cached = self.mx.zeros((out_channels,), dtype=mx_dtype)
            self._zero_biases[cache_key] = cached
        return cached

    def _nax_spec(self, x: array, prefix: str) -> tuple[int, int] | None:
        mx = self.mx
        if self.precision == "source-fp32" or not nax_available(mx):
            return None
        weight = self.weights[f"{prefix}.weight"]
        if weight.ndim != 5 or tuple(int(s) for s in weight.shape[2:]) != (3, 3, 3):
            return None
        in_channels = int(weight.shape[1])
        out_channels = int(weight.shape[0])
        if x.dtype == mx.float32 and in_channels == 1:
            return None
        spatial = (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
        dtype_bits = 16 if x.dtype == mx.float16 else 32
        if nax_conv3d_beneficial(spatial, in_channels, out_channels, dtype_bits=dtype_bits):
            return in_channels, out_channels
        return None

    def _conv_ndhwc(
        self,
        x: array,
        prefix: str,
        *,
        padding: int,
        stride: int = 1,
        affine: array | None = None,
        activation: PackActivation = "none",
        leaky_slope: float = 0.01,
    ) -> array:
        """Apply a named NDHWC convolution using specialized Metal kernels when beneficial."""
        mx = self.mx
        weight = self.weights[f"{prefix}.weight"]
        if (
            weight.ndim == 5
            and padding == 1
            and stride == 1
            and tuple(int(s) for s in weight.shape[2:]) == (3, 3, 3)
        ):
            in_channels = int(weight.shape[1])
            out_channels = int(weight.shape[0])
            if x.dtype == mx.float32 and in_channels == 1:
                w_mlx = self._conv_weight_mlx(f"{prefix}.weight", mx.float32)
                bias_key = f"{prefix}.bias"
                bias = self._weight_for(bias_key, mx.float32) if bias_key in self.weights else None
                return small_channel_conv3d(x, w_mlx, bias, layout="ndhwc", mx=mx)
            if self._nax_spec(x, prefix) is not None:
                w_mlx = self._conv_weight_mlx(f"{prefix}.weight", x.dtype)
                packed = self._nax_cache.get(w_mlx, layout="ndhwc", mx=mx)
                bias = self._bias_for(prefix, out_channels, x.dtype)
                return nax_conv3d(
                    x,
                    packed,
                    bias,
                    layout="ndhwc",
                    affine=affine,
                    activation=activation,
                    leaky_slope=leaky_slope,
                    mx=mx,
                )

        w_mlx = self._conv_weight_mlx(f"{prefix}.weight", x.dtype)
        out = mx.conv3d(x, w_mlx, stride=stride, padding=padding)
        bias_key = f"{prefix}.bias"
        if bias_key in self.weights:
            out = out + self._weight_for(bias_key, x.dtype)
        return out

    def _linear(self, x: array, prefix: str) -> array:
        """Apply a named linear layer and bias, matching ``x``'s dtype."""
        if x.dtype == self.mx.float16:
            return (
                x @ self._weight_for(f"{prefix}.weight", self.mx.float16).T
                + self._weight_for(f"{prefix}.bias", self.mx.float16)
            )
        return x @ self.weights[f"{prefix}.weight"].T + self.weights[f"{prefix}.bias"]

    def _layer_norm(self, x: array, prefix: str) -> array:
        """Apply a named layer normalization on the last axis in float32."""
        x_fp32 = x if x.dtype == self.mx.float32 else x.astype(self.mx.float32)
        return self.mx.fast.layer_norm(
            x_fp32,
            self.weights[f"{prefix}.weight"],
            self.weights[f"{prefix}.bias"],
            1e-6,
        )

    def _instance_norm(self, x: array) -> array:
        # Over (D, H, W) per sample and channel in NDHWC, with no learned scale or shift:
        # the released checkpoint has no instance-norm parameters.
        """Normalize each NDHWC sample and channel over its spatial dimensions in float32."""
        if instance_norm_ndhwc_eligible(x):
            return instance_norm_ndhwc(x, eps=1e-5, out_dtype=self.mx.float32, mx=self.mx)
        x_fp32 = x if x.dtype == self.mx.float32 else x.astype(self.mx.float32)
        mean = self.mx.mean(x_fp32, axis=(1, 2, 3), keepdims=True)
        centered = x_fp32 - mean
        variance = self.mx.mean(self.mx.square(centered), axis=(1, 2, 3), keepdims=True)
        return centered * self.mx.rsqrt(variance + 1e-5)

    def _residual_ndhwc(self, x: array, prefix: str) -> array:
        """Conv-norm-leaky ReLU, conv-norm, add the skip, then leaky ReLU in NDHWC.

        Both convolutions are 3x3x3. The skip is the identity unless the block changes the
        channel count, in which case the checkpoint carries ``conv3`` and the skip is a
        1x1x1 conv followed by instance norm.
        """
        mx = self.mx
        is_fp16 = self.precision == "fast-fp16"
        # A full-resolution block evaluates each convolution and its normalization
        # before building the next, so their temporaries are not live together.
        staged = int(x.shape[1]) >= _STAGED_EDGE
        c1_in = (
            x
            if (not is_fp16 or int(x.shape[-1]) == 1 or x.dtype == mx.float16)
            else x.astype(mx.float16)
        )
        c1 = self._conv_ndhwc(c1_in, f"{prefix}.conv1.conv", padding=1)
        c1_next = c1.astype(mx.float16) if (is_fp16 and c1.dtype != mx.float16) else c1
        if (
            instance_norm_ndhwc_eligible(c1)
            and self._nax_spec(c1_next, f"{prefix}.conv2.conv") is not None
        ):
            aff1 = instance_norm_affine_ndhwc(c1, eps=1e-5, mx=mx)
            if staged:
                mx.eval(c1_next, aff1)
            del c1
            c2 = self._conv_ndhwc(
                c1_next,
                f"{prefix}.conv2.conv",
                padding=1,
                affine=aff1,
                activation="leaky_relu",
                leaky_slope=0.01,
            )
            del c1_next, aff1
        else:
            y = instance_norm_ndhwc(
                c1,
                eps=1e-5,
                leaky_slope=0.01,
                out_dtype=mx.float16 if is_fp16 else mx.float32,
                mx=mx,
            )
            del c1
            if staged:
                mx.eval(y)
            c2 = self._conv_ndhwc(y, f"{prefix}.conv2.conv", padding=1)
            del y
        if staged:
            mx.eval(c2)
        projection = self.weights.get(f"{prefix}.conv3.conv.weight")
        if projection is None:
            skip = x
        elif (
            self.precision in ("source-fp32", "fast-fp32") and x.shape[-1] == 1
            and projection.shape[1:] == (1, 1, 1, 1)
            and f"{prefix}.conv3.conv.bias" not in self.weights
        ):
            # Each stem shortcut channel needs just one full-precision product per voxel.
            skip = x * mx.reshape(projection, (-1,))
        else:
            c3_in = (
                x
                if (not is_fp16 or int(x.shape[-1]) == 1 or x.dtype == mx.float16)
                else x.astype(mx.float16)
            )
            skip = self._conv_ndhwc(c3_in, f"{prefix}.conv3.conv", padding=0)
        return dual_instance_norm_add_act_ndhwc(
            c2,
            skip,
            normalize_x=projection is not None,
            eps=1e-5,
            leaky_slope=0.01,
            out_dtype=mx.float32,
            mx=mx,
        )

    def _decoder_weight(self, key: str, weight: array) -> array:
        cached = self._decoder_weights.get(key)
        if cached is None:
            cached = self.mx.contiguous(self.mx.transpose(weight, (2, 3, 4, 1, 0)))
            self._decoder_weights[key] = cached
        return cached

    def _split_decoder(self, features: array, skip: array) -> tuple[array, array] | None:
        """Avoid the full-resolution 64-channel join for both decoder branches on M5."""
        mx = self.mx
        prefix = "decoder1.conv_block"
        spatial_key = f"{prefix}.conv1.conv.weight"
        shortcut_key = f"{prefix}.conv3.conv.weight"
        spatial = self.weights[spatial_key]
        shortcut = self.weights.get(shortcut_key)
        if not (
            features.shape[1:] == (96, 96, 96, 32)
            and skip.shape == features.shape
            and spatial.shape == (32, 64, 3, 3, 3)
            and shortcut is not None
            and shortcut.shape == (32, 64, 1, 1, 1)
            and f"{prefix}.conv1.conv.bias" not in self.weights
            and f"{prefix}.conv3.conv.bias" not in self.weights
            and features.dtype == skip.dtype == spatial.dtype == shortcut.dtype == mx.float32
            and (apple_gpu_generation(mx) or 0) >= 17
        ):
            return None
        first = decoder_conv(
            features, skip, self._decoder_weight(spatial_key, spatial), mx, transposed=True
        )
        residual = decoder_conv(
            features, skip, self._decoder_weight(shortcut_key, shortcut), mx, transposed=True
        )
        return first, residual

    def _deconv_ndhwc(self, x: array, prefix: str) -> array:
        """Apply the learned 2x transposed convolution in NDHWC."""
        mx = self.mx
        if self.precision != "source-fp32":
            target_dtype = mx.float16 if self.precision == "fast-fp16" else mx.float32
            cache_key = (prefix, target_dtype)
            w_proj = self._deconv_weights.get(cache_key)
            if w_proj is None:
                weight = self._weight_for(f"{prefix}.weight", target_dtype)
                in_channels, out_channels = int(weight.shape[0]), int(weight.shape[1])
                w_proj = mx.contiguous(
                    mx.reshape(
                        mx.transpose(weight, (0, 2, 3, 4, 1)), (in_channels, 8 * out_channels)
                    )
                )
                self._deconv_weights[cache_key] = w_proj
            x_in = x if x.dtype == target_dtype else x.astype(target_dtype)
            batch, depth, height, width, _ = (int(dim) for dim in x_in.shape)
            out_channels = int(self.weights[f"{prefix}.weight"].shape[1])
            projected = x_in @ w_proj
            packed = mx.reshape(projected, (batch, depth, height, width, 2, 2, 2, out_channels))
            return mx.reshape(
                mx.transpose(packed, (0, 1, 4, 2, 5, 3, 6, 7)),
                (batch, 2 * depth, 2 * height, 2 * width, out_channels),
            )
        return to_ndhwc(
            deconv2x_ncdhw(to_ncdhw(x, mx), self.weights[f"{prefix}.weight"], None, mx=mx),
            mx,
        )

    def transformer_level(self, x: array, level: int) -> array:
        """Run one NesT hierarchy level on a channels-first feature map.

        Levels 1 and 2 first aggregate the previous level (3x3x3 conv, LayerNorm over
        channels, 3x3x3 max pool with stride 2), halving each spatial edge. The map is then
        split into non-overlapping 6x6x6 blocks of 216 tokens, given a learned position
        embedding and passed through pre-norm transformer layers whose attention is
        confined to each block, before being merged back to a feature map.

        Args:
            x: float32 ``(B, C_in, E_in, E_in, E_in)``. Level 0 takes the patch
                embedding; levels 1 and 2 take the previous level's output.
            level: 0, 1 or 2 (depth 2, 2, 8 layers; 4, 8, 16 heads).

        Returns:
            ``(B, C, E, E, E)`` with ``E`` divisible by 6 after any pooling. For
            96-cubed windows ``E`` is 24, 12, 6 and ``C`` is 128, 256, 512.

        Raises:
            ValueError: Spatial shape after optional pooling is not cubic, positive,
                and divisible by 6.
        """
        prefix = f"nestViT.levels.{level}"
        is_fp16 = self.precision == "fast-fp16"
        x_ndhwc = to_ndhwc(x, self.mx)
        if level:
            # LayerNorm normalizes the last axis and MLX pooling expects channels-last
            # input, so this stretch stays in NDHWC directly into patchification.
            pool_in = x_ndhwc.astype(self.mx.float16) if is_fp16 else x_ndhwc
            pooled = self._conv_ndhwc(pool_in, f"{prefix}.pool.conv", padding=1)
            x_ndhwc = self.pool(self._layer_norm(pooled, f"{prefix}.pool.norm"))
        batch, edge, height, width, channels = (int(dim) for dim in x_ndhwc.shape)
        if edge <= 0 or edge != height or edge != width or edge % 6 != 0:
            raise ValueError(
                f"UNesT transformer level {level} expects positive cubic spatial edges "
                f"divisible by 6, got {(edge, height, width)}"
            )
        grid = edge // 6
        blocks = grid**3
        x = self.mx.reshape(x_ndhwc, (batch, grid, 6, grid, 6, grid, 6, channels))
        x = self.mx.reshape(
            self.mx.transpose(x, (0, 1, 3, 5, 2, 4, 6, 7)), (batch, blocks, 216, channels)
        )
        x = x + self.weights[f"{prefix}.pos_embed"]
        if is_fp16:
            x = x.astype(self.mx.float16)
        heads = 4 * 2**level
        scale = (channels // heads) ** -0.5
        for layer in range((2, 2, 8)[level]):
            block = f"{prefix}.transformer_encoder.{layer}"
            y = self._layer_norm(x, f"{block}.norm1")
            if is_fp16:
                y = y.astype(self.mx.float16)
            qkv = self._linear(y, f"{block}.attn.qkv")
            qkv = self.mx.reshape(qkv, (batch, blocks, 216, 3, heads, channels // heads))
            # Split into views of the projection. Integer indexing gathers each
            # transposed buffer separately before the attention products.
            if is_fp16:
                qkv = self.mx.transpose(qkv, (3, 0, 1, 4, 2, 5))
                shape = (batch * blocks, heads, 216, channels // heads)
                q, k, v = (self.mx.reshape(part, shape) for part in self.mx.split(qkv, 3))
                attended = self.mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
                # The released graph merges heads with the head index varying fastest
                # (head_dim, heads), not the usual (heads, head_dim); trained weights depend
                # on it.
                y = self.mx.reshape(
                    self.mx.transpose(attended, (0, 2, 3, 1)), (batch, blocks, 216, channels)
                )
            else:
                qkv = self.mx.transpose(qkv, (3, 0, 4, 1, 2, 5))
                q, k, v = (self.mx.squeeze(part, axis=0) for part in self.mx.split(qkv, 3))
                # Keep the source matmul/scale/softmax arithmetic. Small block counts
                # (levels 1 and 2) need no chunking or eval barriers; level 0 streams
                # 8-block chunks asynchronously to bound score-matrix memory without
                # stalling CPU-GPU overlap.
                if blocks <= 8:
                    score = (q @ k.swapaxes(-2, -1)) * scale
                    attention = self.mx.softmax(score, axis=-1)
                    attended = attention @ v
                else:
                    parts: list[array] = []
                    for start in range(0, blocks, 8):
                        stop = min(start + 8, blocks)
                        score = (
                            q[:, :, start:stop] @ k[:, :, start:stop].swapaxes(-2, -1)
                        ) * scale
                        attention = self.mx.softmax(score, axis=-1)
                        part = attention @ v[:, :, start:stop]
                        self.mx.async_eval(part)
                        parts.append(part)
                    attended = self.mx.concatenate(parts, axis=2)
                # The released graph merges heads with the head index varying fastest
                # (head_dim, heads), not the usual (heads, head_dim); trained weights depend
                # on it.
                y = self.mx.reshape(
                    self.mx.transpose(attended, (0, 2, 3, 4, 1)), (batch, blocks, 216, channels),
                )
            x = x + self._linear(y, f"{block}.attn.proj")
            norm2 = self._layer_norm(x, f"{block}.norm2")
            if is_fp16:
                norm2 = norm2.astype(self.mx.float16)
            y = self._linear(norm2, f"{block}.mlp.fc1")
            if is_fp16:
                y = self.nn.gelu(y.astype(self.mx.float32)).astype(self.mx.float16)
            else:
                y = self.nn.gelu(y)
            x = x + self._linear(y, f"{block}.mlp.fc2")
        if is_fp16:
            x = x.astype(self.mx.float32)
        x = self.mx.reshape(x, (batch, grid, grid, grid, 6, 6, 6, channels))
        return self.mx.reshape(
            self.mx.transpose(x, (0, 7, 1, 4, 2, 5, 3, 6)), (batch, channels, edge, edge, edge)
        )

    def __call__(self, x: array) -> array:
        """Predict segmentation logits for admitted 96-cubed NCDHW windows."""
        if x.ndim != 5 or tuple(x.shape[1:]) != (1, 96, 96, 96) or x.dtype != self.mx.float32:
            raise ValueError("UNesT expects float32 Bx1x96x96x96 windows")
        # Patch embedding takes 96^3 to 24^3; each transformer level keeps or halves that.
        # Each stage is evaluated before the next is built: one lazy graph for the
        # whole forward pass keeps every stage's temporaries alive together. The
        # operations are unchanged, so the logits are too.
        x_ndhwc = to_ndhwc(x, self.mx)
        hidden = to_ncdhw(
            self._conv_ndhwc(x_ndhwc, "nestViT.patch_embed.proj", padding=0, stride=4),
            self.mx,
        )
        skips = [hidden]
        for level in range(3):
            hidden = self.transformer_level(hidden, level)
            self.mx.eval(hidden)
            skips.append(hidden)
        enc10_in = self._layer_norm(to_ndhwc(hidden, self.mx), "nestViT.norm")
        if self.precision == "fast-fp16":
            enc10_in = enc10_in.astype(self.mx.float16)
        hidden = self._conv_ndhwc(enc10_in, "encoder10.conv", padding=1, stride=2)
        if hidden.dtype != self.mx.float32:
            hidden = hidden.astype(self.mx.float32)
        # PReLU with the single shared slope stored in encoder10.adn.A.weight.
        hidden = self.mx.where(hidden >= 0, hidden, hidden * self.weights["encoder10.adn.A.weight"])
        hidden = self._instance_norm(hidden)
        self.mx.eval(hidden)
        # Pop skips as encoders consume them, and keep encoder/decoder features in NDHWC
        # to eliminate layout roundtrips around convolutions and skip concatenations.
        s3 = skips.pop()
        s2 = skips.pop()
        s1 = skips.pop()
        s0 = skips.pop()
        del skips
        enc5 = to_ndhwc(s3, self.mx)
        del s3
        enc4 = self._residual_ndhwc(to_ndhwc(s2, self.mx), "encoder4.layer")
        del s2
        enc3 = self._residual_ndhwc(to_ndhwc(s1, self.mx), "encoder3.layer")
        del s1
        enc2_w_dtype = self.mx.float16 if self.precision == "fast-fp16" else self.mx.float32
        # encoder2.blocks.0 is a 1x1x1 transposed convolution with no upsampling, so
        # its (in, out) weight is applied as x @ W on channels-last features.
        enc2 = (
            self._deconv_ndhwc(to_ndhwc(s0, self.mx), "encoder2.transp_conv_init.conv")
            @ self._weight_for("encoder2.blocks.0.conv.weight", enc2_w_dtype)[:, :, 0, 0, 0]
        )
        del s0
        self.mx.eval(enc4, enc3, enc2)
        enc1 = self._residual_ndhwc(x_ndhwc, "encoder1.layer")
        del x_ndhwc
        self.mx.eval(enc1)
        encoders = [enc1, enc2, enc3, enc4, enc5]
        del enc1, enc2, enc3, enc4, enc5
        # Decoder stages 5..1 each upsample 2x and concatenate the skip, coarsest first,
        # popping each encoder skip as it is consumed to free intermediate activations.
        for stage in range(5, 0, -1):
            skip = encoders.pop()
            hidden = self._deconv_ndhwc(hidden, f"decoder{stage}.transp_conv.conv")
            if self.precision == "fast-fp16" and skip.dtype != self.mx.float16:
                skip = skip.astype(self.mx.float16)
            if stage == 1 and self.precision == "source-fp32":
                result = self._split_decoder(hidden, skip)
                if result is not None:
                    # Both projections read the same two volumes. Drop the input
                    # references before evaluating either normalization.
                    first, residual = result
                    del result, hidden, skip
                    self.mx.eval(first, residual)
                    normalized = instance_norm_ndhwc(first, leaky_slope=0.01, mx=self.mx)
                    del first
                    self.mx.eval(normalized)
                    second = self._conv_ndhwc(
                        normalized, "decoder1.conv_block.conv2.conv", padding=1
                    )
                    del normalized
                    self.mx.eval(second)
                    hidden = dual_instance_norm_add_act_ndhwc(second, residual, mx=self.mx)
                    del second, residual
                    self.mx.eval(hidden)
                    continue
            joined = self.mx.concatenate([hidden, skip], axis=-1)
            del skip, hidden
            self.mx.eval(joined)
            hidden = self._residual_ndhwc(joined, f"decoder{stage}.conv_block")
            del joined
            self.mx.eval(hidden)
        return to_ncdhw(self._conv_ndhwc(hidden, "out.conv.conv", padding=0), self.mx)
