"""Video depth and camera pose metrics of MonST3R.

* Video depth: MonST3R's `depth_evaluation` with one scale & shift per sequence (`align_with_lad2`)
  on predictions resized to the ground truth, averaged over sequences weighted by the number of
  valid pixels (as in MonST3R's depth_metric.ipynb).
* Camera pose: ATE / RPE trans / RPE rot of MonST3R's `eval_metrics` (evo, Sim(3)-aligned),
  averaged over sequences.
"""

import os
from typing import Dict, List

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .data import GT_DEPTH, depth_eval, vo_eval


def eval_depth_sequence(dataset: str, pred_depth: np.ndarray, gt_files: List[str]) -> Dict[str, float]:
    """pred_depth: (T, h, w) at any resolution; gt_files: the T ground-truth depth maps."""
    cfg = GT_DEPTH[dataset]
    gt = np.stack([cfg["read"](f) for f in gt_files], axis=0)
    assert len(gt) == len(pred_depth), f"{len(pred_depth)} predicted vs {len(gt)} ground-truth depth maps"
    pred = np.stack([cv2.resize(d, (gt.shape[2], gt.shape[1]), interpolation=cv2.INTER_CUBIC) for d in pred_depth])
    with torch.enable_grad():  # the scale & shift are fitted with Adam
        results, *_ = depth_eval().depth_evaluation(pred, gt, align_with_lad2=True, use_gpu=torch.cuda.is_available(),
                                                    **cfg["eval_kwargs"])
    return {k: float(v) for k, v in results.items()}


def average_depth(results: List[Dict[str, float]]) -> Dict[str, float]:
    weights = [r["valid_pixels"] for r in results]
    keys = [k for k in results[0] if k != "valid_pixels"]
    return {k: float(np.average([r[k] for r in results], weights=weights)) for k in keys}


def c2w_to_tum(cam2world: np.ndarray):
    """(T, 4, 4) camera-to-world -> MonST3R's [poses (T, 7) x y z qw qx qy qz, timestamps (T,)]
    (`c2w_to_tumpose` / `get_tum_poses` of MonST3R's cloud_opt/base_opt.py)."""
    poses = []
    for c2w in cam2world:
        qx, qy, qz, qw = Rotation.from_matrix(c2w[:3, :3]).as_quat()
        poses.append(np.concatenate([c2w[:3, 3], [qw, qx, qy, qz]]))
    return [np.stack(poses), np.arange(len(cam2world)).astype(float)]


def eval_pose_sequence(pred_traj, gt_traj, seq: str, log_file: str) -> Dict[str, float]:
    ate, rpe_trans, rpe_rot = vo_eval().eval_metrics(pred_traj, gt_traj, seq=seq, filename=log_file)
    return {"ATE": float(ate), "RPE_trans": float(rpe_trans), "RPE_rot": float(rpe_rot)}


def average_pose(results: List[Dict[str, float]]) -> Dict[str, float]:
    return {k: float(np.mean([r[k] for r in results])) for k in ["ATE", "RPE_trans", "RPE_rot"]}


def save_prediction(seq_dir: str, depth: np.ndarray = None, cam2world: np.ndarray = None):
    """Saves predictions in MonST3R's format: frame_XXXX.npy depth maps and pred_traj.txt."""
    os.makedirs(seq_dir, exist_ok=True)
    if depth is not None:
        for i, d in enumerate(depth):
            np.save(os.path.join(seq_dir, f"frame_{i:04d}.npy"), d)
    if cam2world is not None:
        vo_eval().save_trajectory_tum_format(c2w_to_tum(cam2world), os.path.join(seq_dir, "pred_traj.txt"))


def load_prediction(seq_dir: str, task: str):
    if task == "depth":
        files = sorted(f for f in os.listdir(seq_dir) if f.startswith("frame_") and f.endswith(".npy"))
        return np.stack([np.load(os.path.join(seq_dir, f)) for f in files]) if files else None
    path = os.path.join(seq_dir, "pred_traj.txt")
    if not os.path.exists(path):
        return None
    data = np.loadtxt(path).reshape(-1, 8)
    return [data[:, 1:], data[:, 0]]
