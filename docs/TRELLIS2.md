# TRELLIS.2 with the mesh post-processing of this package

The mesh post-processing of Sprint3D is not specific to Pixal3D. TRELLIS.2 calls the same GLB export code, and
most of its time is spent there too. `scripts/infer_trellis2.py` runs TRELLIS.2-4B as released and replaces only
what comes after its flows. No student is involved and nothing is trained.

This page is about using it. The numbers of the report (its Table 3) and the commands that reproduce them are in
[REPRODUCE_PAPER.md](REPRODUCE_PAPER.md#trellis2-port).

## Setup

TRELLIS.2 runs in this package's environment ([INSTALL.md](INSTALL.md)); only its checkout and its weights are
needed in addition:

```bash
git clone https://github.com/microsoft/TRELLIS.2 third_party/TRELLIS.2
git -C third_party/TRELLIS.2 checkout 75fbf0183001ed9876c8dbb35de6b68552ee08bd
huggingface-cli download microsoft/TRELLIS.2-4B --revision af44b45f2e35a493886929c6d786e563ec68364d \
    --local-dir weights/trellis2_4b
```

The pipeline also loads `microsoft/TRELLIS-image-large`, `facebook/dinov3-vitl16-pretrain-lvd1689m` (gated) and
`briaai/RMBG-2.0` (gated, CC BY-NC 4.0) from the Hugging Face hub; accept their terms first
([experiments/baselines/README.md](../experiments/baselines/README.md)).

## Run

```bash
python scripts/infer_trellis2.py --image input.png --output out/input.glb \
    --trellis2-weights weights/trellis2_4b
```

- `--list inputs.jsonl --out-dir out/` processes many inputs in one process.
- The first request of a process is slower, because it compiles kernels and tunes the sparse convolutions; use
  `--warmup 1` before timing.
- `--arm` selects the configuration below; `--disable LEVER` switches one of its levers off.
- `--keep-models-on-gpu` switches TRELLIS.2's low-VRAM mode off (see the measurements below); it needs a GPU
  that holds all models at once.

| `--arm` | What changes against TRELLIS.2 as released | Latents |
|---|---|---|
| `mesh_path` (default) | the post-processing after the flows: hole filling, GPU BVH, remeshing, GPU simplification, single-pass GPU chart segmentation, texture bake, lean GLB writer | bitwise equal to those of TRELLIS.2's own `run()` |
| `mesh_path_fa3` | `mesh_path`, and FlashAttention-3 for the 1024 shape flow and the texture flow | same support, different values (see below) |
| `mesh_path_adaptive_remesh` | `mesh_path` with the adaptive half-resolution remesh | bitwise equal; the remeshed geometry changes |
| `stock` | nothing: TRELLIS.2's `run()` and o-voxel's `to_glb`, for comparison | reference |

TRELLIS.2 stays unmodified in every configuration. The mesh path is a wrapper that calls the public stage methods
of its pipeline in the order of its `run()`; `mesh_path_fa3` selects the `flash_attn_3` backend that TRELLIS.2
itself provides, for the forward passes of two flow models only.

## What carries over from Sprint3D, and what does not

| Part of Sprint3D | In TRELLIS.2 |
|---|---|
| Rebuilt mesh post-processing | carried over (`mesh_path`) |
| Mesh pre-processing on a worker thread | carried over, but it does not save time: the texture flow slows down by as much as the mesh work hides |
| FlashAttention-3 for the fine-shape flow and the texture flow | carried over (`mesh_path_fa3`), with the change of the latents described below |
| Shared image conditioning; reuse of keys, values and projections in the texture flow | not carried over: they act on the projection conditioning of Pixal3D, which TRELLIS.2 does not have (one DINOv3 pass per image size is already what TRELLIS.2 does) |
| Distilled students | not carried over: they are adapters of the Pixal3D flow models; TRELLIS.2 would need its own |

## Measurements

### In the report

Table 3 of the report: TRELLIS.2-4B on the 40-object subset of the validation set (80 inputs), one H200. The mesh
path reduces the median end-to-end time from 112.7 s to 16.9 s (6.7× [5.4, 8.6]; 5.7× in the conservative
estimate), and the differences to TRELLIS.2 in normal-map PSNR, mean angular error and base-color PSNR have
confidence intervals that include zero. [REPRODUCE_PAPER.md](REPRODUCE_PAPER.md#trellis2-port) has the commands.

### After the report: the example images of TRELLIS.2 on an H100

The numbers below are not in the report. They were measured on 2026-11-15 with other inputs and another GPU than
Table 3 and are not comparable with it row by row.

- Inputs: the 72 example images that TRELLIS.2 ships (`assets/example_image` at the pinned commit), seed 42, the
  export settings of the report (1,000,000 faces, 4096 x 4096 texture).
- Machine: four processes in parallel on one node, each with one NVIDIA H100 and 15 CPU cores (AMD EPYC 9654,
  `OMP_NUM_THREADS=8`), 18 inputs per process, the three configurations in one process with their order rotated
  per input, outputs on a local disk. The first 3 inputs of each process are excluded, which leaves 60 inputs.
- Each process ran its inputs twice. The first pass starts with an empty kernel-tuning cache (the default of
  `time_trellis2.py`), the second pass with the cache of the first. The table is the second pass.
- Environment: PyTorch 2.8.0 with CUDA 12.8, FlashAttention 2.7.4 and FlashAttention-3 3.0.0b1. This is not the
  pinned environment of [INSTALL.md](INSTALL.md) (PyTorch 2.7.0).
- The node belonged to an interactive job of another user. The run started when its GPUs were idle, and a
  supervisor checked every 15 s that no other process used a GPU; none did during the passes reported here. The
  CPU load of other users was not monitored.

| Configuration | End-to-end, median | Mean | 90th percentile | Post-processing, median | Flows, median | Speed-up [95 % CI] |
|---|---:|---:|---:|---:|---:|---:|
| TRELLIS.2 (official) | 123.4 s | 128.0 s | 169.6 s | 101.7 s | 17.3 s | – |
| `mesh_path` | 20.7 s | 22.5 s | 36.8 s | 1.9 s | 18.6 s | 5.9× [5.4, 6.9] |
| `mesh_path_fa3` | 17.3 s | 18.7 s | 29.1 s | 1.9 s | 15.1 s | 7.1× [6.3, 8.0] |

End-to-end is the sum of the synchronised stages, the definition of the report's table (wall clock:
123.5, 20.8 and 17.4 s). Flows is the image conditioning and the three flows; post-processing is
everything after them on the critical path. The speed-up is the ratio of the medians against TRELLIS.2 (official),
with a percentile interval of a bootstrap over inputs (10,000 resamples).

- The first pass, with an empty kernel-tuning cache, gives 125.7, 21.1 and 17.3 s
  (6.0× [5.2, 6.6] and 7.3× [6.4, 8.0]): the tuning of the kernels hardly changes the medians.
- `mesh_path_fa3` against `mesh_path`: 1.20× [1.14, 1.21] end to end; the shape cascade takes
  8.3 s instead of 10.4 s and the texture flow 4.8 s instead of 5.9 s (medians).
- In `mesh_path` the flows take 5 % longer than in the official run, because the texture flow shares the GPU
  with the mesh work on the worker thread.
- The official post-processing spends 85.9 s in `to_glb` and 15.3 s in writing the GLB (medians).

### TRELLIS.2's low-VRAM mode

TRELLIS.2 runs in its low-VRAM mode by default: every stage moves its model to the GPU and back to the CPU, in
every request. On a GPU with enough memory, `--keep-models-on-gpu` switches this off (TRELLIS.2's own
`low_vram=False`). This is a setting of TRELLIS.2, not a part of Sprint3D, and it does not change the latents.
A third pass over the same inputs, with the same processes and the tuned cache, measured it for every
configuration:

| Configuration, models kept on the GPU | End-to-end, median | Post-processing, median | Flows, median | Against the same configuration in low-VRAM mode | Against TRELLIS.2 (official) in low-VRAM mode |
|---|---:|---:|---:|---:|---:|
| TRELLIS.2 (official) | 116.7 s | 98.6 s | 15.7 s | 1.06× | 1.1× [1.0, 1.1] |
| `mesh_path` | 19.1 s | 1.8 s | 17.4 s | 1.09× | 6.5× [5.9, 7.7] |
| `mesh_path_fa3` | 15.4 s | 1.8 s | 13.5 s | 1.13× | 8.0× [7.2, 9.0] |

With the models on the GPU, the mesh path is 6.1× [5.6, 7.4] and `mesh_path_fa3` 7.6× [6.8, 8.7] faster than
TRELLIS.2 (official) with the same setting. The sha256 of the shape and texture latents equals that of the
low-VRAM pass for 216 of 216 requests. The peak of the allocated GPU memory rises from 21.1 to 37.2 GiB
(largest request of `mesh_path_fa3`).

### How close the outputs are

The example images have no ground truth, so these runs say how far the outputs of two configurations are from
each other, not which one is better. The report evaluates the mesh path against ground truth (its Table 3);
`mesh_path_fa3` has not been evaluated against ground truth.

Latents, all 72 inputs (`latent_agreement.py`):

- `mesh_path` and TRELLIS.2 (official): bitwise equal for 72 of 72 inputs, shape and texture.
- Every configuration gives bitwise the same latents in both passes (72 of 72).
- `mesh_path_fa3` and `mesh_path`: the same support for 72 of 72 inputs, but other values. The relative L2
  difference is 8.2 % for the shape latent at the median (3.4 to 13.9 %) and 7.4 % for the texture latent
  (2.5 to 17.0 %); the cosine similarity is 0.9966 and 0.9972 at the median. One attention call differs
  by about 0.1 % between the two kernels, and both are 0.2 % from a float32 reference; twelve sampling steps
  amplify this.

Rendered outputs (`view_agreement.py`: six views, 512 x 512, unlit base color; mean over the inputs):

| Pair | Inputs | Base-color PSNR [95 % CI] | SSIM | Mask IoU | Normal angle | Worst input (PSNR) |
|---|---:|---:|---:|---:|---:|---:|
| TRELLIS.2 (official), two runs with the same latents | 72 | 40.7 dB [40.0, 41.4] | 0.9974 | 0.9983 | 5.4° | 33.9 dB |
| `mesh_path`, two runs with the same latents | 72 | 40.4 dB [39.6, 41.1] | 0.9969 | 0.9981 | 5.4° | 33.6 dB |
| `mesh_path` against TRELLIS.2 (official), same latents | 72 | 40.3 dB [39.5, 41.0] | 0.9969 | 0.9980 | 5.5° | 33.0 dB |
| `mesh_path_fa3` against `mesh_path` | 72 | 38.2 dB [37.4, 38.9] | 0.9942 | 0.9970 | 6.4° | 28.5 dB |
| `mesh_path`, seed 43 against seed 42 | 12 | 18.8 dB [17.3, 20.2] | 0.8551 | 0.7728 | 37.8° | 14.1 dB |

- The export is not deterministic: two runs of TRELLIS.2 (official) on the same latents agree at 40.7 dB. `mesh_path`
  differs from TRELLIS.2 (official) by about as much (40.3 dB).
- `mesh_path_fa3` is 2.2 dB below that level: a measurable change of the output, far smaller than that of another
  seed (18.8 dB). The worst input is a tree with thin foliage (28.5 dB).
- The normal angle is the mean angle between the flat face normals of the two meshes on the pixels both cover; two
  triangulations of the same surface already differ by about 5°.

## Reproduce the measurements above

```bash
# input list: the example images that TRELLIS.2 ships
python - <<'PY'
import json, pathlib
d = pathlib.Path("third_party/TRELLIS.2/assets/example_image").resolve()
rows = [{"id": "ex_" + p.name[:12], "path": str(p)} for p in sorted(d.iterdir())]
pathlib.Path("inputs").mkdir(exist_ok=True)
pathlib.Path("inputs/trellis2_examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
PY

# timing: the three configurations in one process, order rotated per input; latents kept for the comparison.
# Run it a second time into a new directory with --autotune-cache set to a copy of runs/t2/autotune_cache.json
# for the second pass, and with --keep-models-on-gpu for the pass without the low-VRAM mode.
python experiments/trellis2_mesh_path/time_trellis2.py --list inputs/trellis2_examples.jsonl --out-dir runs/t2 \
    --arms stock,mesh_path,mesh_path_fa3 --save-latents \
    --trellis2-src third_party/TRELLIS.2 --trellis2-weights weights/trellis2_4b
python experiments/trellis2_mesh_path/summarize_trellis2.py --run stock=runs/t2/stock \
    --run mesh_path=runs/t2/mesh_path --run mesh_path_fa3=runs/t2/mesh_path_fa3 --exclude-first 3 \
    --markdown results/trellis2_examples.md

# agreement of the latents and of the rendered outputs
python experiments/trellis2_mesh_path/latent_agreement.py --reference mesh_path=runs/t2/mesh_path \
    --run mesh_path_fa3=runs/t2/mesh_path_fa3 --out results/trellis2_latents.json
python experiments/trellis2_mesh_path/view_agreement.py --reference stock=runs/t2/stock \
    --run mesh_path=runs/t2/mesh_path --run mesh_path_fa3=runs/t2/mesh_path_fa3 \
    --pair mesh_path_fa3=mesh_path --out results/trellis2_views.json
```
