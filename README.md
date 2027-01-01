<div align="center">

# UNesT

Segment the renal cortex, medulla and collecting system in contrast-enhanced CT scans.

[![PyPI](https://img.shields.io/pypi/v/unest-mlx)](https://pypi.org/project/unest-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/unest-mlx)](https://pypi.org/project/unest-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/unest-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/unest-mlx/blob/v0.5.2/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/unest-renal-ct-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/unest-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/unest-mlx/main/docs/showcase.png" alt="Contrast CT → kidney cortex, medulla and collecting system, with a detailed renal view." width="100%"></a>

<sub>CT views from [AMOS22](https://doi.org/10.5281/zenodo.7262581), shared under CC BY-SA 4.0.</sub>

[Model guide](https://medmlx.org/models/unest-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/unest-renal-ct-mlx) · [Original model](https://github.com/Project-MONAI/model-zoo)

</div>

| Input | Output |
| :--- | :--- |
| Contrast-enhanced CT · NIfTI | Renal labels on the input grid |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `unest` | 349 MB | 4.0 GB | 512×512×99 contrast CT |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "unest-mlx>=0.5.2"
```

## Run

```python
from unest_mlx import run

result = run(image_path="ct.nii.gz", output_dir="out")
print(result["outputs"]["mask"])
```

Weights download from `MedMLX/unest-renal-ct-mlx` on first use; `medmlx setup unest`
downloads them ahead of time. For local weights, pass the folder containing
`unest.safetensors` as `weights_path`.

To segment several CTs with one loaded network, use `load_model`. It takes
`weights_path` and `precision`; each `model.run` call takes the other arguments of `run`:

```python
from unest_mlx import load_model

with load_model() as model:
    for case in ["case1", "case2"]:
        model.run(image_path=f"{case}.nii.gz", output_dir=f"out/{case}")
```

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | One 3D CT in NIfTI (`.nii` or `.nii.gz`), in Hounsfield units |
| `output_dir` | Directory for `mask.nii.gz` |
| `weights_path` | Optional folder containing `unest.safetensors` |
| `overwrite` | `False` by default, which refuses to replace an existing mask |
| `sw_batch_size` | Windows per network call, 4 by default; fewer lower peak memory |
| `precision` | `source-fp32` (default, exact source parity), `fast-fp32`, `tf32` (Apple M5 or newer), or `fast-fp16` |

- **Input:** arterial or portal-venous contrast-enhanced CT. Meter and micron spatial
  units are converted to millimeters; unspecified is taken as millimeters.
- **Mask:** float32 labels on the input grid as the reader interprets its header:

  | Label | Structure |
  | ---: | :--- |
  | 0 | Background |
  | 1 | Kidney cortex |
  | 2 | Medulla |
  | 3 | Pelvicalyceal system |

- **Return value:** `{"outputs": {"mask": path}, "artifacts": {"mask": ...}, "details": {...}}`.
  The mask artifact is a label map on the input grid with the four labels above; `details`
  holds label counts, shapes, orientation, sliding-window settings, MLX device and elapsed time.
- **Errors:** invalid inputs raise `InvalidInputError`; missing or mismatched weights
  raise `AssetNotReadyError` with the download location.

### Limits

| Limit | Detail |
| :--- | :--- |
| Contrast phase | Arterial or portal-venous only; on the non-contrast scans we tried, the kidneys were missed |
| Precision | `tf32` is a process-wide setting; start a new process to change between `tf32` and any other `precision` |

### Python API

```python
import mlx.core as mx
import numpy as np
from unest_mlx import UNesT, UNesTPredictor, validate_weights

loaded = mx.load("unest.safetensors")
weights = validate_weights({key: np.array(value) for key, value in loaded.items()})
network = UNesT(
    {key: mx.array(value) for key, value in weights.items()}, mx=mx, precision="source-fp32"
)
predictor = UNesTPredictor(network, mx=mx)

volume = np.zeros((1, 1, 96, 96, 96), dtype=np.float32)  # preprocessed CT, Bx1xDxHxW
logits = predictor(volume)  # NumPy float32, Bx4xDxHxW
```

To match `run`, reorient CT data to RAS, resample to 1 mm spacing with bilinear
interpolation, clip to −175 through 250 HU and scale to `[0, 1]`. `UNesTPredictor`
returns raw logits on that grid. It uses 96³ windows with 0.5 overlap, constant
blending and `sw_batch_size=4` by default.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `unest` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `segment` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]>=0.18.0"
medmlx doctor unest
medmlx describe unest
```

Open `outputs/cli-kidneys/mask.nii.gz` over the original CT and check the renal labels.

```sh
medmlx run unest image_path=ct.nii.gz output_dir=outputs/cli-kidneys
```

## License

[Apache-2.0](https://github.com/MedMLX/unest-mlx/blob/v0.5.2/LICENSE). See [third-party notices](https://github.com/MedMLX/unest-mlx/blob/v0.5.2/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms.
