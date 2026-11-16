#!/usr/bin/env python3
r"""Agreement of the outputs of TRELLIS.2 arms on inputs without ground truth (e.g. TRELLIS.2's example images).

    python experiments/trellis2_mesh_path/view_agreement.py --reference stock=runs/t2/stock \
        --run mesh_path=runs/t2/mesh_path --run mesh_path_fa3=runs/t2/mesh_path_fa3 \
        --pair mesh_path_fa3=mesh_path --out results/trellis2_views.json

colour_metrics.py scores the products against the input image and needs the ground-truth camera of an evaluation
set. This script needs only the products (``<dir>/<id>/model.glb`` of time_trellis2.py): it renders two products of
the same input from the same six cameras and compares the images. Compared: every ``--run`` with the reference,
and the pairs given with ``--pair``.

Placement: both products are used in the frame of their GLB (TRELLIS.2's export frame, y up) and normalised with the
bounding box of the first product of the pair (centre and largest extent), so they are pixel-registered where their
geometry agrees; nothing is fitted. Views: four azimuths (0, 90, 180, 270 degrees) at 20 degrees elevation, one view
from above (70 degrees) and one from below (-60 degrees); perspective, 40 degrees field of view, radius 2.6,
512 x 512. Rendering: the renderer of eval/metrics/render.py (nvdiffrast, exact float32), white background.

Per view: PSNR and SSIM of the unlit base colour (``tex_psnr``, ``tex_ssim``; LPIPS with ``--lpips``), the IoU of
the two masks (``mask_iou``) and, on the pixels both products cover, the mean angle between their flat
camera-space normals (``normal_mean_deg``). Per pair and input: the mean over the six views. Summary per pair: the
mean over inputs with a 95 % percentile interval of a bootstrap over inputs (10,000 resamples, seed 20260918), the
median and the worst input.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for extra in (HERE, REPO / "eval"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from colour_metrics import image_metrics, named, product_glb, unlit  # noqa: E402

RES = 512
FOV_DEG = 40.0
RADIUS = 2.6
VIEWS = (("az000", 0.0, 20.0), ("az090", 90.0, 20.0), ("az180", 180.0, 20.0), ("az270", 270.0, 20.0),
         ("above", 0.0, 70.0), ("below", 0.0, -60.0))
KEYS = ("tex_psnr", "tex_ssim", "tex_lpips", "mask_iou", "normal_mean_deg")
HIGHER_IS_BETTER = {"tex_psnr": True, "tex_ssim": True, "tex_lpips": False, "mask_iou": True, "normal_mean_deg": False}
N_BOOT = 10_000
SEED = 20260918


def bbox_placement(vertices: np.ndarray) -> Tuple[np.ndarray, float]:
    """Centre and largest extent of the axis-aligned bounding box."""
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    return (lo + hi) / 2.0, float((hi - lo).max())


def normal_angle_deg(a, b, mask) -> Optional[float]:
    """Mean angle (degrees) between two unit normal maps on ``mask``; None when the mask is empty."""
    import torch

    if not bool(mask.any()):
        return None
    x, y = a[mask].double(), b[mask].double()
    # atan2(|x cross y|, x . y): accurate for small angles, where acos of a rounded dot product is not
    angle = torch.atan2(torch.linalg.cross(x, y, dim=-1).norm(dim=-1), (x * y).sum(-1))
    return float(torch.rad2deg(angle).mean())


def render_views(mesh, centre, extent, rz, device, res: int = RES) -> Dict[str, Dict[str, Any]]:
    import torch

    from metrics.render import lookat_c2w, mesh_texture_tensors, perspective_clip, render_normals, world_to_cam

    V = torch.as_tensor((np.asarray(mesh.vertices, np.float64) - centre) / extent, dtype=torch.float32, device=device)
    F = torch.as_tensor(np.asarray(mesh.faces, np.int64), dtype=torch.int64, device=device)
    tex = mesh_texture_tensors(mesh, device)
    fov = math.radians(FOV_DEG)
    out = {}
    for tag, azimuth, elevation in VIEWS:
        Vc = world_to_cam(V, lookat_c2w(azimuth, elevation, RADIUS, up_axis="y"))
        clip = perspective_clip(Vc, fov)
        colour, mask = unlit(rz, clip, F, tex, res, device)
        out[tag] = {"colour": colour, "mask": mask, "normal": render_normals(rz, Vc, F, clip, res)["normal"]}
    return out


def compare_views(x: Dict[str, Dict[str, Any]], y: Dict[str, Dict[str, Any]], lpips=None) -> Dict[str, Any]:
    per_view = {}
    for tag, _, _ in VIEWS:
        vx, vy = x[tag], y[tag]
        m = image_metrics(vx["colour"], vy["colour"], lpips)
        both = vx["mask"] & vy["mask"]
        m["mask_iou"] = round(float(both.sum()) / max(float((vx["mask"] | vy["mask"]).sum()), 1.0), 5)
        angle = normal_angle_deg(vx["normal"], vy["normal"], both)
        if angle is not None:
            m["normal_mean_deg"] = round(angle, 4)
        per_view[tag] = m
    mean = {}
    for key in KEYS:
        values = [v[key] for v in per_view.values() if key in v]
        if values:
            mean[key] = round(float(np.mean(values)), 5)
    return {"per_view": per_view, "mean": mean}


def summarise(values: List[float], higher_is_better: bool) -> Dict[str, Any]:
    v = np.asarray(values, np.float64)
    rng = np.random.default_rng(SEED)
    boot = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(axis=1)
    return {"n": int(len(v)), "mean": float(v.mean()), "ci95": [float(np.percentile(boot, 2.5)),
                                                                 float(np.percentile(boot, 97.5))],
            "median": float(np.median(v)), "worst": float(v.min() if higher_is_better else v.max())}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, metavar="NAME=DIR", help="arm directory of time_trellis2.py")
    ap.add_argument("--run", action="append", default=[], metavar="NAME=DIR", help="another arm (repeatable)")
    ap.add_argument("--pair", action="append", default=[], metavar="A=B",
                    help="also compare two runs with each other (e.g. mesh_path_fa3=mesh_path)")
    ap.add_argument("--list", default=None, help="input list (id per line as JSON); default: the reference's products")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lpips", action="store_true", help="also LPIPS (AlexNet; needs the metric models of eval/)")
    ap.add_argument("--cpu", action="store_true", help="CPU rasteriser of eval/tests (tests only; edge pixels differ)")
    a = ap.parse_args(argv)
    reference = named([a.reference], "--reference")
    runs = named(a.run, "--run")
    ref_name, ref_dir = next(iter(reference.items()))
    if ref_name in runs:
        raise SystemExit(f"{ref_name!r} is both the reference and a run")
    directories = {ref_name: ref_dir, **runs}
    pairs = [(name, ref_name) for name in runs]
    for p in a.pair:
        x, _, y = p.partition("=")
        if x not in directories or y not in directories or x == y:
            raise SystemExit(f"--pair {p!r}: both names must be distinct --reference / --run names")
        pairs.append((x, y))
    if a.list:
        ids = [json.loads(line)["id"] for line in Path(a.list).read_text().splitlines() if line.strip()]
    else:
        ids = sorted(p.parent.name for p in ref_dir.glob("*/model.glb") if not p.parent.name.startswith("_"))
    ids = ids[: a.limit or None]
    if not ids:
        raise SystemExit("no inputs")

    import torch

    from metrics.geometry import load_product_mesh

    if a.cpu:
        sys.path.insert(0, str(REPO / "eval" / "tests"))
        from cpu_raster import CPURaster

        rz, device = CPURaster(), "cpu"
    else:
        from metrics import precision
        from metrics.render import Raster

        precision.enforce_exact_fp32()
        rz, device = Raster("cuda"), "cuda"
    lpips = None
    if a.lpips:
        from metrics.normal_maps import LPIPSScorer

        lpips = LPIPSScorer(device, net="alex")

    out: Dict[str, Any] = {"definition": __doc__, "views": [list(v) for v in VIEWS], "res": RES, "fov_deg": FOV_DEG,
                           "radius": RADIUS, "pairs": [f"{x}__vs__{y}" for x, y in pairs], "lpips": lpips is not None,
                           "rasteriser": "cpu" if a.cpu else "nvdiffrast", "per_input": {}, "started_unix": time.time()}
    with torch.no_grad():
        for ident in ids:
            entry: Dict[str, Any] = {"pairs": {}, "products": {}, "errors": {}}
            try:
                meshes = {}
                for name, directory in directories.items():
                    glb = product_glb(directory, ident)
                    if glb is None:
                        entry["errors"][name] = "product missing"
                        continue
                    meshes[name] = load_product_mesh(glb)
                    entry["products"][name] = {"faces": int(len(meshes[name].faces)),
                                               "vertices": int(len(meshes[name].vertices))}
                for x, y in pairs:
                    if x not in meshes or y not in meshes:
                        continue
                    centre, extent = bbox_placement(np.asarray(meshes[x].vertices, np.float64))
                    entry["pairs"][f"{x}__vs__{y}"] = compare_views(
                        render_views(meshes[x], centre, extent, rz, device),
                        render_views(meshes[y], centre, extent, rz, device), lpips)
            except Exception as error:  # recorded; the next input follows
                entry["errors"]["fatal"] = f"{error!r}\n{traceback.format_exc()[-800:]}"
            out["per_input"][ident] = entry
            if device == "cuda":
                torch.cuda.empty_cache()
            print(json.dumps({"input": ident, "pairs": {k: v["mean"] for k, v in entry["pairs"].items()},
                              "errors": list(entry["errors"])}), flush=True)
    out["summary"] = {}
    for x, y in pairs:
        name = f"{x}__vs__{y}"
        means = [e["pairs"][name]["mean"] for e in out["per_input"].values() if name in e["pairs"]]
        out["summary"][name] = {key: summarise([m[key] for m in means if key in m], HIGHER_IS_BETTER[key])
                                for key in KEYS if any(key in m for m in means)}
    out["finished_unix"] = time.time()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({name: {k: round(v["mean"], 4) for k, v in s.items()} for name, s in out["summary"].items()}),
          flush=True)
    return 0 if not any(e["errors"] for e in out["per_input"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
