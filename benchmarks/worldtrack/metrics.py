"""WorldTrack metrics.

Per clip, predictions are aligned to the ground truth either by a global median scale
("global") or by a closed-form Sim(3) ("sim3_closed"), using the official implementation
`compute_average_pts_within_thresh` of St4RTrack (`dust3r/track_eval_util.py`). Reported are
the average fraction of points within the metric thresholds (APD, higher is better) and the
end-point error (EPE, lower is better), on all points and on dynamic points only ("dyn").

The per-clip selection of query points and the averaging over clips follow St4RTrack's
`dust3r/track_eval.py`.
"""

import math
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from ..official import load_module
from .data import Clip

ALIGNMENTS = ["global", "sim3_closed"]


def _official():
    return load_module("St4RTrack", "dust3r/track_eval_util.py")


def _metric(gt, pred, scaling, intrinsics):
    apd, _, _, _, epe = _official().compute_average_pts_within_thresh(
        gt, pred, scaling=scaling, intrinsics_params=intrinsics, compute_epe=True)
    return float(apd), float(epe)


def eval_track_clip(clip: Clip, tracks: torch.Tensor, verbose: bool = True) -> Dict[str, float]:
    """tracks: (T, H, W, 3) predicted positions of frame 0's pixels at every time, in any
    world frame (aligned per clip). Returns {} if the clip has no visible query point."""
    vis0 = clip.visibility[0]
    if vis0.sum() == 0:
        print(f"Warning: no visible points in {clip.name}")
        return {}
    T = len(clip.frames)
    tracks = torch.as_tensor(tracks)[:T]
    query_uv = clip.query_uv[vis0]
    gt = clip.tracks_world[:, vis0]

    # query pixels at the prediction resolution, dropping those outside the image
    gt_size = np.array(clip.frames[0].size)               # (W, H)
    pred_size = np.array(tracks.shape[1:3][::-1])         # (W, H)
    query_uv = query_uv * pred_size / gt_size
    inside = (query_uv[:, 0] >= 0) & (query_uv[:, 0] < pred_size[0]) & \
             (query_uv[:, 1] >= 0) & (query_uv[:, 1] < pred_size[1])
    if inside.sum() < len(query_uv) and verbose:
        print(f"Warning: {len(query_uv) - inside.sum()} out-of-bounds points in {clip.name}")
    query_uv, gt = query_uv[inside], gt[:, inside]
    pred = tracks[:, query_uv[:, 1].astype(int), query_uv[:, 0].astype(int)]  # (T, N, 3)

    # dynamic points: total GT motion over the clip larger than 1cm
    dyn = np.linalg.norm(gt[1:] - gt[:-1], axis=-1).sum(0) > 0.01

    res = {}
    for scaling in ALIGNMENTS:
        res[f"apd_{scaling}"], res[f"epe_{scaling}"] = _metric(gt, pred, scaling, clip.intrinsics)
        if dyn.sum() > 0:
            res[f"apd_{scaling}_dyn"], res[f"epe_{scaling}_dyn"] = _metric(
                gt[:, dyn], pred[:, dyn], scaling, clip.intrinsics)
        else:
            res[f"apd_{scaling}_dyn"] = res[f"epe_{scaling}_dyn"] = float("nan")
    res["frac_dynamic"] = float(dyn.mean())
    return res


def eval_recon_clip(clip: Clip, points: torch.Tensor, max_depth: float = 5) -> Dict[str, float]:
    """points: (T, H, W, 3) predicted pointmaps of every frame in a common world frame."""
    T = len(clip.frames)
    points = torch.as_tensor(points)[:T].float()
    points = F.interpolate(points.permute(0, 3, 1, 2), size=clip.points_world.shape[1:3],
                           mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    valid = (clip.depth > 0.1) & (clip.depth < max_depth)
    gt = clip.points_world[valid][None]          # (1, N, 3)
    pred = points[torch.from_numpy(valid)][None]  # (1, N, 3)
    res = {}
    for scaling in ALIGNMENTS:
        res[f"apd_{scaling}"], res[f"epe_{scaling}"] = _metric(gt, pred, scaling, clip.intrinsics)
    return res


def aggregate(results: List[Dict[str, float]]) -> Dict[str, float]:
    """Averages over clips. As in St4RTrack, APD averages skip NaNs, while every EPE is
    divided by the number of clips with a valid overall EPE (clips without dynamic points
    count as 0 in the dynamic EPE)."""
    results = [r for r in results if r]
    keys = sorted({k for r in results for k in r if k.startswith(("apd_", "epe_"))})
    n_epe = sum(not math.isnan(r["epe_global"]) for r in results)
    out = {}
    for k in keys:
        vals = [r[k] for r in results if k in r and not math.isnan(r[k])]
        if k.startswith("apd_"):
            out[k] = float(np.mean(vals)) if vals else float("nan")
        else:
            out[k] = sum(vals) / n_epe if n_epe else float("nan")
    out["num_clips"] = len(results)
    return out
