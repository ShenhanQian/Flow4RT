"""WorldTrack evaluation: world-space 3D tracking and 4D reconstruction.

    python -m benchmarks.worldtrack.run --method flow4rt --weights checkpoints/flow4rt.safetensors \
        --data_root data/worldtrack_release --output_dir outputs/worldtrack/flow4rt
"""

import argparse
import glob
import inspect
import json
import os
import time

from ..methods import add_method_args, get_method
from .data import RECON_SUBSETS, TRACK_SUBSETS, load_recon_clip, load_track_clip
from .metrics import ALIGNMENTS, aggregate, eval_recon_clip, eval_track_clip

# rows of the paper table: (task, subset, metrics)
TABLE = [
    ("track", "adt_mini", ["apd", "apd_dyn", "epe", "epe_dyn"]),
    ("track", "ds_mini", ["apd", "apd_dyn", "epe", "epe_dyn"]),
    ("track", "po_mini", ["apd", "apd_dyn", "epe", "epe_dyn"]),
    ("track", "pstudio_mini", ["apd", "epe"]),
    ("recon", "po_mini", ["apd", "epe"]),
    ("recon", "tum", ["apd", "epe"]),
]


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", default="flow4rt")
    parser.add_argument("--data_root", default="data/worldtrack_release")
    parser.add_argument("--output_dir", default=None, help="default: outputs/worldtrack/<method>")
    parser.add_argument("--tasks", nargs="+", default=["track", "recon"], choices=["track", "recon"])
    parser.add_argument("--subsets", nargs="+", default=None, help="default: all subsets of each task")
    parser.add_argument("--num_frames", type=int, default=64, help="first frames of each clip")
    parser.add_argument("--max_clips", type=int, default=None, help="for quick tests")
    args, _ = parser.parse_known_args()
    add_method_args(parser, args.method)
    args = parser.parse_args()
    args.output_dir = args.output_dir or os.path.join("outputs", "worldtrack", args.method)
    return args


def run_subset(method, task, subset, args):
    clips = sorted(glob.glob(os.path.join(args.data_root, subset, "*.npz")))[:args.max_clips]
    if not clips:
        print(f"No clips found in {os.path.join(args.data_root, subset)}, skipping")
        return None
    per_clip = []
    accepts_queries = "query_uv" in inspect.signature(method.predict).parameters
    for i, path in enumerate(clips):
        t0 = time.time()
        if task == "track":
            clip = load_track_clip(path, args.num_frames)
            # query-based methods only decode the evaluated pixels of frame 0
            kwargs = {"query_uv": clip.query_uv[clip.visibility[0]]} if accepts_queries else {}
            res = eval_track_clip(clip, method.predict(clip.frames, **kwargs)["tracks"])
        else:
            clip = load_recon_clip(path, args.num_frames)
            res = eval_recon_clip(clip, method.predict(clip.frames)["points"])
        res = {"clip": clip.name, **res}
        per_clip.append(res)
        print(f"[{task}/{subset} {i + 1}/{len(clips)}] {clip.name} "
              + " ".join(f"{k}={v:.4f}" for k, v in res.items() if isinstance(v, float))
              + f" ({time.time() - t0:.1f}s)", flush=True)

    summary = aggregate([{k: v for k, v in r.items() if k != "clip"} for r in per_clip])
    with open(os.path.join(args.output_dir, f"{task}_{subset}.json"), "w") as f:
        json.dump({"summary": summary, "clips": per_clip}, f, indent=1)
    print(f"== {task}/{subset}: " + " ".join(f"{k}={v:.4f}" for k, v in summary.items()), flush=True)
    return summary


def format_table(results):
    lines = []
    for scaling in ALIGNMENTS:
        header, values = [], []
        for task, subset, metrics in TABLE:
            s = results.get((task, subset))
            for m in metrics:
                name, dyn = m.split("_")[0], m.endswith("_dyn")
                key = f"{name}_{scaling}" + ("_dyn" if dyn else "")
                header.append(f"{subset}/{task}/{m}")
                values.append(f"{s[key]:.4f}" if s and key in s else "-")
        lines.append(f"# {scaling} alignment\n" + "\t".join(header) + "\n" + "\t".join(values))
    return "\n".join(lines)


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print(vars(args))
    method = get_method(args.method)(**vars(args), benchmark="worldtrack")

    results = {}
    for task in args.tasks:
        for subset in args.subsets or (TRACK_SUBSETS if task == "track" else RECON_SUBSETS):
            if subset in (TRACK_SUBSETS if task == "track" else RECON_SUBSETS):
                results[(task, subset)] = run_subset(method, task, subset, args)

    table = format_table(results)
    print(table)
    with open(os.path.join(args.output_dir, "summary.txt"), "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()
