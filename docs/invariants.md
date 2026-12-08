# Formal Invariants

Two mathematical invariants in `unest-mlx` are proved via Z3 SMT-LIB2 scripts under `tests/proofs/` and verified by `tests/proofs/test_proofs.py`.

## `_sleef_expf` Range Reduction and Exponent Packing (`sleef_expf.smt2`)

In `unest_mlx.transforms._sleef_expf`, inputs are partitioned into four mutually exclusive, exhaustive regimes before calling `np.rint(...).astype(np.int32)`:

1. **NaN**: `np.isnan(x)` passes through as `NaN`.
2. **Underflow**: `x < -104` returns `0.0` (float32).
3. **Overflow**: `x > 88.72283` (`0x42b17217`, the largest float32 with a finite exponential) returns `+inf`.
4. **In-range**: `-104 <= x <= 88.72283` enters the SLEEF `expf_u10` reduction.

Because out-of-range and non-finite lanes are masked to `0.0` prior to integer conversion:

- The rounded exponent `q = rint(x * log2(e))` satisfies `-150 <= q <= 128`.
- Splitting `q` into `half = q >> 1` and `q - half` yields IEEE-754 biased exponents `half + 127` and `q - half + 127` strictly within `[52, 191]`, inside the normal float32 biased-exponent range `[1, 254]`.
- Shifting either biased exponent by 23 bits never overflows into the sign bit or produces subnormal, `inf`, or `nan` scaling factors.

## UNesT Spatial Hierarchy and Geometry (`unest_geometry.smt2`)

For `UNesT.transformer_level` and `UNesT.__call__` on `96^3` windows:

- **Hierarchy consistency**: `nestViT.patch_embed` (stride 4) maps `96 -> 24`; `MaxPool3d(kernel=3, stride=2, padding=1)` maps `24 -> 12 -> 6`; `encoder10` maps `6 -> 3`; and the five `2x` transposed-convolution decoder stages reconstruct `6 -> 12 -> 24 -> 48 -> 96`, matching every encoder skip shape.
- **Non-overlapping `6x6x6` block tiling**: `transformer_level` requires positive cubic spatial edges with `edge % 6 == 0`. Whenever `edge % 6 != 0`, integer division `6 * (edge // 6) < edge` would silently truncate boundary voxels.
- **8-block attention chunking**: For `blocks >= 1`, partitioning `[0, blocks)` into `[8*k, min(8*k + 8, blocks))` covers every block once with chunk size in `[1, 8]`.
