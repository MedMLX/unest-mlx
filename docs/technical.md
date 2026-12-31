# Technical notes

These notes cover what each speed and memory change does in the UNesT runner,
how much it saves and what stays bit-identical. The [README](../README.md)
covers usage. Every change below leaves the pre-softmax logits and the written
masks unchanged.

## Summary

| Change | Effect | Output change |
| :--- | :--- | :--- |
| [Overlapped inference](#overlapped-inference-and-stitching) | Inference and stitching 80.78 → 74.04 s (8.3%), peak MLX 6.72 → 6.24 GiB on HCC_063 (M1 Max) | Byte-identical masks |
| [Staged network evaluation](#staged-network-evaluation) | Peak MLX 5.99 → 3.95 GB on HCC_063 (M5 Max); runner call 26.5 → 27.8 s | Byte-identical masks |
| [Separable resampling](#separable-resampling) | Warm preprocessing 587 → 293 ms and restoration 884 → 367 ms on HCC_004; end-to-end change within the 2% band | Bit-identical logits and masks |
| [MLX cache cap](#paired-cap-sweep) | In the sweep, footprint fell 29.6% to 39.7% and full run time rose by 4.9% to 46.4% | Byte-identical masks |

## Measurement setup

| Measurements | Mac | macOS | Python | MLX | NumPy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Overlapped inference | M1 Max, 64 GB | 27.2.1 | 3.13.5 | 0.32.5 | 2.5.4 |
| Staged evaluation | M5 Max | — | — | 0.32.5 | — |
| Resampling and cache | M1 Max, 64 GiB | 27.2.1 | 3.13.17 | 0.32.4 | 2.5.4 |

- **Inputs:** [HCC-TACE-Seg](https://www.cancerimagingarchive.net/collection/hcc-tace-seg/)
  HCC_004 (512×512×79, inference grid 320×320×196) and HCC_063 (512×512×99,
  inference grid 440×440×246).
- **Inference:** batches of four 96³ windows at 50% overlap in float32, with
  the released `unest.safetensors` (revision `42ac739` for the resampling and
  cache runs).
- **Pairs:** values are medians of fresh-process runs, in alternating or
  rotating order, with a priming or warmup call per variant. Intervals are 96.9%
  paired intervals of candidate to baseline.
- **Memory:** peak MLX comes from its allocator. Process footprint comes from
  macOS `time -l`.

## Overlapped inference and stitching

On the M1 Max, overlapping the GPU with host stitching cuts median inference and
stitching on HCC_063 from **80.78 to 74.04 s** (8.3%) and peak MLX allocation
from 6.72 to 6.24 GiB. Each written mask matched the baseline byte for byte.

| HCC-TACE-Seg HCC_063 | Baseline | Overlapped inference |
| --- | ---: | ---: |
| Window inference and stitching (s) | 80.78 | 74.04 |
| Full runner call (s) | 85.51 | 78.75 |
| Peak MLX allocation (GiB) | 6.72 | 6.24 |
| Peak process footprint (GiB) | 13.87 | 12.31 |

Workload: the 512×512×99 scan resampled to 440×440×246, producing 405 windows
of 96³ voxels at 50% overlap. In a separate baseline profile, the 102 network
calls accounted for 71.02 of 74.74 s, including synchronization and
finite-value checks. The sliding-window routine spent 3.36 s in its own body.
The four stitched FP32 channels occupied 726.7 MiB and the count map occupied
181.7 MiB.

What changed:

- The GPU starts the next batch while the host accumulates the previous batch
  in the original window order.
- Each batch computes a single finite-value flag for all logits, including
  padded voxels.
- The decoder concatenates skip features in the convolution's channel-last
  layout and reuses centered values in instance normalization.
- Both variants used the default MLX cache policy.

Setup: baseline `a73dc0e` against the changed predictor, checkpoint `6dd7d53`,
six alternating fresh-process pairs. The full call includes checkpoint loading
and NIfTI writing. The 96.9% paired time ratios were 0.875–0.948 for inference
and stitching and 0.882–0.951 for the full call. All 190,502,400 stitched logits
matched bit for bit in a separate HCC_063 comparison. On HCC_004, all
80,281,600 stitched logits and the compressed mask also matched on an M5 Max
using checkpoint `dea2e46` for both runs.

## Staged network evaluation

Evaluating the network in stages lowers peak MLX allocation by about 2 GB
without changing any output. The network evaluates each transformer level,
encoder and decoder stage before building the next, releases the upsampled
features and skip once they are concatenated, and evaluates each convolution of
a full-resolution residual block separately. The operations are unchanged.
Evaluating a batch stage by stage ends the overlap between its network call and
the host accumulation of the previous batch.

On HCC_063 (M5 Max, MLX 0.32.5), peak MLX allocation fell from **5.99 to
3.95 GB** and the full runner call took 26.5 s before and 27.8 s after. The
written masks matched byte for byte.

For one batch of four windows from the same scan, the logits matched bit for bit
in every precision mode. Each batch time is the best of three calls in one
process, and each peak is the MLX allocator peak after a reset before the call.

| Precision | Peak MLX before → after (GB) | Batch time before → after (ms) |
| --- | ---: | ---: |
| `source-fp32` | 5.573 → 3.536 | 314 → 328 |
| `fast-fp32` | 6.273 → 4.166 | 311 → 314 |
| `tf32` | 6.273 → 4.166 | 297 → 312 |
| `fast-fp16` | 4.727 → 3.977 | 218 → 224 |

## Separable resampling

For axis-aligned grids in the fused affine path, the CPU resampler uses
one-dimensional coordinates. It preserves the eight interpolation corners, the
order of the float64 weight products and corner sums, and the float32 rounding
before label selection. The end-to-end time intervals below fall within the 2%
minimum-effect band.

Baseline `24228e8`. Six counted rounds ran per scan, rotating four variants with
partially balanced order. Each variant had a cache-priming call before its first
counted call. Each counted call ran in a fresh process from NIfTI loading
through mask publication, including checkpoint loading. The table gives medians
for the baseline and separable resampler. The paired time ratio is candidate to
baseline elapsed time.

| HCC-TACE-Seg input | Source grid | Inference grid | Elapsed (s) | Paired time ratio | Peak MLX (GiB) | Peak process footprint (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| HCC_004 | 512×512×79 | 320×320×196 | 31.39 → 30.51 | 0.955–0.995 | 6.72 → 6.72 | 13.08 → 12.76 |
| HCC_063 | 512×512×99 | 440×440×246 | 84.22 → 82.66 | 0.945–0.985 | 6.72 → 6.72 | 14.51 → 14.20 |
| HCC_004 oblique copy | 512×512×79 | 328×320×196 | 31.49 → 31.48 | 0.965–1.022 | 6.72 → 6.72 | 13.08 → 13.07 |

- **Stages:** in separate paired calls on HCC_004, median warm preprocessing
  fell from 587 to 293 ms (0.477–0.517), and mask restoration fell from 884 to
  367 ms (0.411–0.419). Each stage sample used two measured calls after a cold
  call. Restoration used the baseline softmax probabilities and the original CT
  grid.
- **Oblique copy:** it preserves the HCC_004 voxels and adds a centered shear of
  0.15 x voxels per z voxel, which exercises the general resampler.
- **Output:** across all three inputs, every float32 logit bit before softmax
  and every byte of the written `mask.nii.gz` matched the baseline.

## Options measured and left out

Two further changes were measured in the same runs. Both kept every pre-softmax
logit bit and every byte of the written mask.

- **Reusing centered values in instance normalization:** elapsed time fell to
  29.60 s on HCC_004 (ratio 0.925–0.948) and 79.11 s on HCC_063 (0.918–0.941),
  and peak MLX memory rose from 6.72 GiB to 7.56 GiB on every input. The 12.6%
  increase exceeds the 2% peak-memory limit.
- **Float32 fused multiply-add** that takes the round-to-odd path only for
  float32 midpoints and sums outside the normal float32 range: softmax fell from
  1,322 ms to 845 ms (ratio 0.633–0.647) and elapsed time on HCC_004 to 30.86 s
  (0.966–0.987). It matched the existing kernel on 62,405,224 array lanes,
  including ties and non-finite values, but raised `TypeError` for a scalar
  negative zero and for the smallest scalar subnormal.

## MLX buffer cache

By default, `medmlx-core` limits MLX's free buffer cache to 512 MiB, 1 GiB or
2 GiB based on system memory. Set `MEDMLX_MLX_CACHE_LIMIT_MB` to a size in MiB
to override that limit or to `off` to leave the MLX setting unchanged.

The sweep used the separable resampler above, in float32.

### Uncapped memory attribution

One instrumented run per scan sampled macOS physical footprint
(`proc_pid_rusage`) and the MLX allocator counters at the stage boundaries and
on a 10 ms sampling loop. The process value in each row is the footprint at the
sample. The MLX peak is cumulative. All values are GiB.

| Input | Stage | MLX active | MLX cache | MLX peak | Process footprint |
| --- | --- | ---: | ---: | ---: | ---: |
| HCC_004 | After loading | 0.32 | 0.18 | 0.43 | 1.19 |
| HCC_004 | After inference | 0.32 | 10.90 | 6.72 | 12.18 |
| HCC_004 | Peak during softmax | 0.32 | 10.90 | 6.72 | 12.77 |
| HCC_004 | After mask publication | <0.01 | 11.22 | 6.72 | 12.38 |
| HCC_063 | After loading | 0.32 | 0.19 | 0.43 | 1.78 |
| HCC_063 | After inference | 0.32 | 11.31 | 6.72 | 13.64 |
| HCC_063 | Peak during softmax | 0.32 | 11.31 | 6.72 | 14.22 |
| HCC_063 | After mask publication | <0.01 | 11.64 | 6.72 | 13.38 |

- **Cache share:** the free cache accounted for 85.3% of the HCC_004 peak and
  79.5% of the HCC_063 peak. Loaded weights accounted for another 0.32 GiB on
  each scan. Subtracting the two allocator counters leaves 1.55 and 2.58 GiB,
  respectively, for host arrays, allocator and driver overhead, and other
  process memory.
- **Host volumes:** the CT (39.5 and 99.0 MiB), the preprocessed input (76.6 and
  181.7 MiB) and the stitched logits reused as probabilities (306.3 and
  726.7 MiB). Inference also uses a one-channel stitch count map and window
  batches.
- **Softmax:** by the softmax peak, the process footprint had grown by a further
  0.59 and 0.58 GiB from the end of inference.

### Paired cap sweep

No cap qualified. Each cap lowered median peak process footprint by 29.6% to
39.7% across the two scans, but the full-run interval for every cap was above
the 3% slowdown allowance on both scans.

Setup: six counted rounds rotated the six variants separately for each scan,
with a fresh-process warmup per variant. Each invocation ran the public runner
from image and checkpoint loading through mask publication. The full-run
measurement also includes Python startup. The trial changed the cache limit only
while the predictor ran sliding-window inference. Full-run time and peak
footprint came from macOS `time -l`, and inference time spans the predictor
through host stitching. The table reports medians and the 96.9% paired interval
for full-run time relative to that scan's uncapped baseline.

| Input | Cache limit | Full run (s) | Inference (s) | Peak MLX (GiB) | Peak process footprint (GiB) | Paired full-run change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HCC_004 | Uncapped | 30.45 | 27.84 | 6.72 | 12.76 | — |
| HCC_004 | 0 | 41.22 | 38.63 | 6.72 | 7.69 | +32.2% to +35.5% |
| HCC_004 | 256 MiB | 37.21 | 34.59 | 6.72 | 7.81 | +19.9% to +22.9% |
| HCC_004 | 512 MiB | 34.59 | 31.97 | 6.72 | 7.83 | +11.8% to +14.2% |
| HCC_004 | 1 GiB | 34.16 | 31.55 | 6.72 | 8.19 | +9.6% to +12.6% |
| HCC_004 | 2 GiB | 32.67 | 30.02 | 6.72 | 8.89 | +4.9% to +15.2% |
| HCC_063 | Uncapped | 82.61 | 77.75 | 6.72 | 14.24 | — |
| HCC_063 | 0 | 115.73 | 110.87 | 6.72 | 8.74 | +38.1% to +46.4% |
| HCC_063 | 256 MiB | 101.89 | 97.02 | 6.72 | 8.88 | +23.2% to +27.8% |
| HCC_063 | 512 MiB | 95.16 | 90.33 | 6.72 | 8.87 | +14.9% to +19.6% |
| HCC_063 | 1 GiB | 94.03 | 89.19 | 6.72 | 9.25 | +13.2% to +18.2% |
| HCC_063 | 2 GiB | 89.13 | 84.28 | 6.72 | 10.02 | +7.4% to +12.2% |

The counted MLX peaks varied by at most 1 KiB per scan, and every median rounds
to 6.72 GiB. All 72 counted masks and 12 warmup masks matched the uncapped bytes
under `cmp`.

### Footprint during the 2 GiB trial

The process peak moved to inference in the instrumented 2 GiB runs.

- **Inference:** at the highest footprint samples, MLX accounted for about 74%
  of the footprint. HCC_004 used 3.77 GiB active and 2.74 GiB cached at
  8.83 GiB process footprint. HCC_063 used 5.45 GiB active and 1.90 GiB cached
  at 10.00 GiB. MLX can exceed the requested limit between freeing a buffer and
  trimming the cache on a later allocation ([MLX cache limit](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_cache_limit.html#mlx-core-set-cache-limit)).
- **Restoration:** it resamples four probability channels in blocks on up to
  eight threads. It topped out at 3.57 and 4.17 GiB of process footprint, an
  increase of 148 and 194 MiB from the start of restoration (1.6% and 1.9% of
  the respective full-run peaks). The existing 306.3 and 726.7 MiB probability
  buffers are still live during restoration.
