"""Video depth and camera pose evaluation (MonST3R protocol).

    python -m benchmarks.video_depth_pose.run --method flow4rt --weights checkpoints/flow4rt.safetensors \
        --data_root data/monst3r --output_dir outputs/video_depth_pose/flow4rt

Every sequence goes through the method in a single pass. Predictions are written in MonST3R's
format to <output_dir>/<dataset>/<seq>/ (frame_XXXX.npy depth maps, pred_traj.txt camera-to-world
poses) and the metrics are computed from these files, so predictions made elsewhere (e.g. by a
baseline in its own environment) can be evaluated with --method none.
"""

import argparse
import json
import os
import time

import torch

from ..methods import add_method_args, get_method
from .data import BENCHMARKS, Dataset
from .metrics import (average_depth, average_pose, eval_depth_sequence, eval_pose_sequence, load_prediction,
                      save_prediction)

DELTA1 = "δ < 1.25"


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", default="flow4rt", help="'none' to only evaluate existing predictions")
    parser.add_argument("--data_root", default="data/monst3r",
                        help="folder with MonST3R's evaluation data (sintel, bonn, kitti, tum, scannetv2)")
    parser.add_argument("--output_dir", default=None, help="default: outputs/video_depth_pose/<method>")
    parser.add_argument("--benchmarks", nargs="+", default=list(BENCHMARKS), choices=list(BENCHMARKS))
    parser.add_argument("--overwrite", action="store_true", help="recompute existing predictions")
    parser.add_argument("--pose_crop", action="store_true",
                        help="center-crop the frames for the pose benchmarks (MonST3R's default for pose; "
                             "depth is always evaluated on resized, uncropped frames)")
    args, _ = parser.parse_known_args()
    if args.method != "none":
        add_method_args(parser, args.method)
    args = parser.parse_args()
    args.output_dir = args.output_dir or os.path.join("outputs", "video_depth_pose", args.method)
    return args


def predict_sequence(method, dataset, seq, seq_dir, overwrite, crop):
    """Runs the method on a sequence unless its predictions exist already."""
    have = os.path.exists(os.path.join(seq_dir, "pred_traj.txt"))
    if method is None or (have and not overwrite):
        return
    pred = method.predict(dataset.frames(seq), crop=crop)
    save_prediction(seq_dir, depth=pred["depth"].cpu().numpy(), cam2world=pred["cam2world"].cpu().numpy())
    del pred
    torch.cuda.empty_cache()


def run_benchmark(method, name, args):
    dataset_name, task, all_seqs = BENCHMARKS[name]
    dataset = Dataset(dataset_name, args.data_root)
    crop = task == "pose" and args.pose_crop
    pred_root = os.path.join(args.output_dir, dataset_name + ("_crop" if crop else ""))
    per_seq, skipped = {}, {}
    seqs = dataset.sequences(all_seqs)
    for i, seq in enumerate(seqs):
        t0 = time.time()
        seq_dir = os.path.join(pred_root, seq)
        predict_sequence(method, dataset, seq, seq_dir, args.overwrite, crop)
        pred = load_prediction(seq_dir, task)
        if pred is None:
            skipped[seq] = "no prediction"
            continue
        if task == "depth":
            res = eval_depth_sequence(dataset_name, pred, dataset.gt_depth_files(seq))
        else:
            if not dataset.gt_trajectory_is_finite(seq):
                skipped[seq] = "non-finite ground-truth poses"
                continue
            gt = dataset.gt_trajectory(seq)
            log_dir = os.path.join(args.output_dir, "pose_logs", name)
            os.makedirs(log_dir, exist_ok=True)
            res = eval_pose_sequence(pred, gt, seq, os.path.join(log_dir, f"{seq}.txt"))
        per_seq[seq] = res
        print(f"[{name} {i + 1}/{len(seqs)}] {seq} " + " ".join(
            f"{k}={v:.4f}" for k, v in res.items() if k in ("Abs Rel", DELTA1, "ATE", "RPE_trans", "RPE_rot"))
              + f" ({time.time() - t0:.1f}s)", flush=True)

    results = list(per_seq.values())
    summary = (average_depth(results) if task == "depth" else average_pose(results)) if results else {}
    summary["num_seq"] = len(results)
    for seq, why in skipped.items():
        print(f"[{name}] skipped {seq}: {why}")
    with open(os.path.join(args.output_dir, f"{name}.json"), "w") as f:
        json.dump({"summary": summary, "skipped": skipped, "sequences": per_seq}, f, indent=1)
    print(f"== {name}: " + json.dumps(summary), flush=True)
    return summary


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print(vars(args))
    method = None if args.method == "none" else get_method(args.method)(**vars(args), benchmark="video_depth_pose")

    lines = []
    for name in args.benchmarks:
        s = run_benchmark(method, name, args)
        if BENCHMARKS[name][1] == "depth":
            lines.append(f"{name} ({s['num_seq']}): Abs Rel {s.get('Abs Rel', float('nan')):.4f}  "
                         f"delta<1.25 {s.get(DELTA1, float('nan')):.4f}")
        else:
            lines.append(f"{name} ({s['num_seq']}): ATE {s.get('ATE', float('nan')):.4f}  "
                         f"RPE trans {s.get('RPE_trans', float('nan')):.4f}  RPE rot {s.get('RPE_rot', float('nan')):.4f}")
    print("\n".join(lines))
    with open(os.path.join(args.output_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
