#!/usr/bin/env python3
r"""Numerical agreement of the latents of two TRELLIS.2 arms.

    python experiments/trellis2_mesh_path/time_trellis2.py --list inputs.jsonl --out-dir runs/t2 \
        --arms mesh_path,mesh_path_fa3 --save-latents ...
    python experiments/trellis2_mesh_path/latent_agreement.py --reference mesh_path=runs/t2/mesh_path \
        --run mesh_path_fa3=runs/t2/mesh_path_fa3 --out results/trellis2_latents.json

The arms that keep TRELLIS.2's attention kernel produce bitwise equal latents (the sha256 values of timing.jsonl).
``mesh_path_fa3`` runs two flows on another attention kernel, so its latents differ; this script says by how
much. For every input with ``<dir>/<id>/latents.npz`` in the reference and in a run it reports, for the
shape latent and for the texture latent:

  same_support   the coordinates are identical (same tokens in the same order) and, for the shape latent, the
                 resolution of the cascade is the same
  bitwise        the feature bytes are identical
  rel_l2         ||run - reference||_2 / ||reference||_2 over all features         (only with the same support)
  max_abs        largest absolute difference of one feature value
  cosine         cosine similarity of the two feature vectors

and, over the inputs, the number with the same support, the number that are bitwise equal, and the median and the
maximum of ``rel_l2`` and ``max_abs``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

LATENTS_FILE = "latents.npz"


def named(values: List[str], flag: str) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for v in values:
        if "=" not in v:
            raise SystemExit(f"{flag} expects NAME=DIR, got {v!r}")
        name, path = v.split("=", 1)
        if not name or name in out:
            raise SystemExit(f"{flag}: empty or repeated name {name!r}")
        out[name] = Path(path)
    return out


def compare_features(run: np.ndarray, ref: np.ndarray) -> Dict[str, Any]:
    """Agreement of two feature arrays of the same shape."""
    a, b = run.astype(np.float64).ravel(), ref.astype(np.float64).ravel()
    diff = a - b
    norm_b = float(np.linalg.norm(b))
    denom = float(np.linalg.norm(a)) * norm_b
    return {"bitwise": bool(run.tobytes() == ref.tobytes()),
            "rel_l2": float(np.linalg.norm(diff) / norm_b) if norm_b > 0 else None,
            "max_abs": float(np.abs(diff).max()) if diff.size else 0.0,
            "cosine": float(a @ b / denom) if denom > 0 else None}


def compare_latents(run, ref) -> Dict[str, Any]:
    """``run`` / ``ref``: mappings with shape_feats, shape_coords, tex_feats, tex_coords, resolution."""
    out: Dict[str, Any] = {}
    same_resolution = int(run["resolution"]) == int(ref["resolution"])
    for kind in ("shape", "tex"):
        coords_run, coords_ref = run[f"{kind}_coords"], ref[f"{kind}_coords"]
        same = bool(coords_run.shape == coords_ref.shape and np.array_equal(coords_run, coords_ref))
        if kind == "shape":
            same = same and same_resolution
        entry: Dict[str, Any] = {"same_support": same, "tokens": [int(coords_run.shape[0]), int(coords_ref.shape[0])]}
        if same and run[f"{kind}_feats"].shape == ref[f"{kind}_feats"].shape:
            entry.update(compare_features(run[f"{kind}_feats"], ref[f"{kind}_feats"]))
        out[kind] = entry
    out["resolution"] = [int(run["resolution"]), int(ref["resolution"])]
    return out


def summarise(per_input: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_inputs": len(per_input)}
    for kind in ("shape", "tex"):
        entries = [e[kind] for e in per_input.values() if kind in e]
        with_values = [e for e in entries if e.get("rel_l2") is not None]
        stats: Dict[str, Any] = {"same_support": sum(bool(e["same_support"]) for e in entries),
                                 "bitwise": sum(bool(e.get("bitwise")) for e in entries),
                                 "compared": len(with_values)}
        for key in ("rel_l2", "max_abs", "cosine"):
            values = [e[key] for e in with_values if e.get(key) is not None]
            if values:
                stats[key] = {"median": float(np.median(values)), "min": float(np.min(values)),
                              "max": float(np.max(values))}
        out[kind] = stats
    return out


def ids_of(directory: Path) -> List[str]:
    return sorted(p.parent.name for p in directory.glob(f"*/{LATENTS_FILE}") if not p.parent.name.startswith("_"))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, metavar="NAME=DIR", help="arm directory of time_trellis2.py")
    ap.add_argument("--run", action="append", default=[], metavar="NAME=DIR", help="another arm (repeatable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    reference = named([a.reference], "--reference")
    runs = named(a.run, "--run")
    if not runs:
        raise SystemExit("give at least one --run")
    ref_name, ref_dir = next(iter(reference.items()))
    ref_ids = ids_of(ref_dir)
    if not ref_ids:
        raise SystemExit(f"{ref_dir}: no <id>/{LATENTS_FILE} (run time_trellis2.py with --save-latents)")
    out: Dict[str, Any] = {"definition": __doc__, "reference": ref_name, "runs": {}}
    for name, directory in runs.items():
        per_input: Dict[str, Dict[str, Any]] = {}
        for ident in ref_ids:
            path = directory / ident / LATENTS_FILE
            if not path.is_file():
                continue
            with np.load(ref_dir / ident / LATENTS_FILE) as ref, np.load(path) as run:
                per_input[ident] = compare_latents(run, ref)
        summary = summarise(per_input)
        out["runs"][name] = {"summary": summary, "per_input": per_input}
        print(json.dumps({"run": name, "reference": ref_name, **summary}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
