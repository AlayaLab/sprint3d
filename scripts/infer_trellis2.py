#!/usr/bin/env python3
"""Image(s) -> textured GLB(s) with TRELLIS.2 and the post-processing of this package.

TRELLIS.2-4B runs unmodified, with its released weights, samplers and seed (pipeline type ``1024_cascade``,
1,000,000 faces and a 4096 x 4096 texture). What comes after the flows is replaced by this package's mesh path
(hole filling, GPU BVH, remeshing, GPU simplification, single-pass GPU chart segmentation, texture bake, lean GLB
writer); no student is involved and nothing is trained. See docs/TRELLIS2.md.

Single image:

    python scripts/infer_trellis2.py --image input.png --output out/input.glb

Many inputs in one process (JSON lines with ``id`` and ``path``; ``id`` names the outputs):

    python scripts/infer_trellis2.py --list inputs.jsonl --out-dir out/

Configurations (``--arm``, defined in experiments/trellis2_mesh_path/mesh_path.py):

    mesh_path                  the mesh path only (default): the latents are bitwise those of TRELLIS.2's own run()
    mesh_path_fa3              mesh_path, and FlashAttention-3 for the 1024 shape flow and the texture flow: faster,
                               but the latent values change (on a GPU without FlashAttention-3 it runs as mesh_path)
    mesh_path_adaptive_remesh  mesh_path with the adaptive half-resolution remesh (changes the geometry)
    stock                      TRELLIS.2 as released (its run() and o-voxel's to_glb), for comparison

TRELLIS.2 itself is needed as a checkout at the pinned commit (``--trellis2-src``, default
``third_party/TRELLIS.2``) together with the TRELLIS.2-4B weights (``--trellis2-weights``: a local directory or a
Hugging Face id); experiments/baselines/README.md has the commands. The first request of a process includes
one-off costs (kernel compilation and tuning): use ``--warmup 1`` before timing.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for sub in ("src", "experiments/baselines", "experiments/trellis2_mesh_path"):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))

DEFAULT_ARM = "mesh_path"
USER_ARMS = ("mesh_path", "mesh_path_fa3", "mesh_path_adaptive_remesh", "stock")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="input image (RGBA with alpha, or RGB: TRELLIS.2 removes the background)")
    src.add_argument("--list", help="JSON lines file with 'id' and 'path' per input (processed in order)")
    ap.add_argument("--output", help="output .glb path (with --image)")
    ap.add_argument("--out-dir", help="output directory (with --list): <id>.glb")
    ap.add_argument("--arm", default=DEFAULT_ARM, choices=USER_ARMS, help=f"configuration (default: {DEFAULT_ARM})")
    ap.add_argument("--disable", action="append", default=[], metavar="LEVER",
                    help="switch a lever of the configuration off (repeatable); see docs/LEVERS.md")
    ap.add_argument("--fa2", action="store_true",
                    help="use FlashAttention-2 for the two flows of mesh_path_fa3 (non-Hopper GPUs)")
    ap.add_argument("--keep-models-on-gpu", action="store_true",
                    help="switch TRELLIS.2's low-VRAM mode off (its own low_vram=False): faster on a large GPU, same "
                         "latents; needs the memory for all models at once")
    ap.add_argument("--trellis2-src", default=None,
                    help="TRELLIS.2 checkout at the pinned commit (default: $FASTPIXAL3D_TRELLIS2_SRC or "
                         "third_party/TRELLIS.2)")
    ap.add_argument("--trellis2-weights", default=None,
                    help="TRELLIS.2-4B: local directory or Hugging Face id (default: microsoft/TRELLIS.2-4B)")
    ap.add_argument("--hf-home", default=None, help="Hugging Face cache (HF_HOME)")
    ap.add_argument("--offline", action="store_true", help="do not contact the Hugging Face hub")
    ap.add_argument("--seed", type=int, default=42, help="TRELLIS.2's seed (default 42, as in its example.py)")
    ap.add_argument("--warmup", type=int, default=0,
                    help="untimed requests on the first input before the others (default 0; use 1 before timing)")
    ap.add_argument("--timing-json", default=None, help="write timings and statistics here")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads (OpenMP / MKL)")
    ap.add_argument("--tf32", choices=("on", "off"), default="on",
                    help="on (default, the measured configuration): float32 cuBLAS matmuls may use TF32 "
                         "(TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1); off: full float32")
    ap.add_argument("--autotune-cache", default=None, help="FlexGEMM autotune cache file (kept between runs)")
    args = ap.parse_args(argv)
    if args.image and not args.output:
        ap.error("--image needs --output")
    if args.list and not args.out_dir:
        ap.error("--list needs --out-dir")
    if args.warmup < 0:
        ap.error("--warmup must be >= 0")
    if args.arm == "stock" and (args.disable or args.fa2):
        ap.error("--disable and --fa2 apply to the mesh-path configurations only")
    return args


def jobs_from_args(args):
    """``[(id, image path, output path)]`` of the request."""
    if args.image:
        output = Path(args.output)
        return [(output.stem, str(Path(args.image).expanduser().resolve()), output)]
    import baseline_io

    out_dir = Path(args.out_dir)
    return [(ident, path, out_dir / f"{ident}.glb") for ident, path in baseline_io.read_list(args.list)]


def run_request(method, image: str, output: Path, seed: int):
    """One request: the GLB at ``output``; returns ``{"timings", "stats"}`` (times as in the timing harness:
    ``e2e_s`` is the wall clock from reading the image to the closed GLB file)."""
    import torch

    import baseline_io

    output.parent.mkdir(parents=True, exist_ok=True)
    stages = baseline_io.Stages()
    scratch = Path(tempfile.mkdtemp(prefix=".trellis2_", dir=str(output.parent)))
    try:
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        stats = method.run(image, scratch, seed, stages) or {}
        if cuda:
            torch.cuda.synchronize()
        e2e = time.perf_counter() - started
        stats.update(method.after_request())
        produced = scratch / baseline_io.OUTPUT
        if not produced.is_file() or produced.stat().st_size == 0:
            raise RuntimeError(f"no output was written for {image}")
        os.replace(produced, output)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        baseline_io.release_memory()
    timings = stages.timings()
    timings["e2e_s"] = round(e2e, 6)
    timings.update({k: round(v, 6) for k, v in method.derived(timings).items()})
    stats["glb_bytes"] = output.stat().st_size
    return {"timings": timings, "stats": stats}


def main(argv=None) -> int:
    args = parse_args(argv)
    import baseline_io
    from mesh_path import arm_levers, build_arm
    from trellis2_pipeline import WEIGHTS, default_source

    if args.arm != "stock":
        try:
            arm_levers(args.arm, args.disable)            # argument errors before anything is loaded
        except (KeyError, ValueError) as error:
            raise SystemExit(str(error.args[0] if error.args else error))
    env = baseline_io.configure_process(threads=args.threads, tf32=args.tf32 == "on", hf_home=args.hf_home,
                                        offline=args.offline, autotune_cache=args.autotune_cache)
    jobs = jobs_from_args(args)
    method = build_arm(args.arm, args.disable, source=args.trellis2_src or default_source(),
                       weights=args.trellis2_weights or WEIGHTS, record_latents=False,
                       attention_fallback="fa2" if args.fa2 else None, keep_models_on_gpu=args.keep_models_on_gpu)
    started = time.perf_counter()
    info = method.load()
    load_s = time.perf_counter() - started
    attention = sorted(set((info.get("flow_attention") or {}).values())) or ["flash_attn"]
    print(f"[infer_trellis2] {args.arm} loaded in {load_s:.1f} s (flow attention: {', '.join(attention)})", flush=True)

    warmups = []
    first_id, first_image, first_output = jobs[0]
    for i in range(args.warmup):
        res = run_request(method, first_image, first_output.with_name(f".warmup_{i}_{first_output.name}"), args.seed)
        first_output.with_name(f".warmup_{i}_{first_output.name}").unlink(missing_ok=True)
        warmups.append(res["timings"]["e2e_s"])
        print(f"[infer_trellis2] warmup {i}: e2e {warmups[-1]:.3f} s", flush=True)

    runs = []
    for ident, image, output in jobs:
        res = run_request(method, image, output, args.seed)
        res["id"] = ident
        runs.append(res)
        print(f"[infer_trellis2] {ident}: e2e {res['timings']['e2e_s']:.3f} s, "
              f"{res['stats'].get('output_faces')} faces -> {output}", flush=True)

    if args.timing_json:
        report = {"arm": args.arm, "levers_disabled": sorted(args.disable), "settings": method.settings(),
                  "load_info": info, "load_s": round(load_s, 3), "warmup_e2e_s": warmups, "seed": args.seed,
                  "runs": runs, "timings": runs[-1]["timings"] if runs else None, "process_env": env}
        Path(args.timing_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.timing_json).write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
