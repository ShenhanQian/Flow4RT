"""Readers for the WorldTrack benchmark clips (St4RTrack, https://github.com/HavenFeng/St4RTrack).

Each clip is an .npz with JPEG frames, camera intrinsics, world-to-camera extrinsics and either
3D tracks (`tracks_XYZ`, `visibility`) or depth maps (`depth_map`, reconstruction subsets).
World coordinates are re-expressed in the camera of the first frame.

Ported from `dust3r/datasets/tapvid3d.py` of St4RTrack (`load_npz_data`, `load_npz_data_recon`,
`project_points_to_video_frame`); only the fields used by the evaluation are kept.
"""

import os
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import PIL.Image

TRACK_SUBSETS = ["adt_mini", "pstudio_mini", "po_mini", "ds_mini"]
RECON_SUBSETS = ["po_mini", "tum"]


@dataclass
class Clip:
    name: str
    frames: List[PIL.Image.Image]
    intrinsics: np.ndarray            # (4,) fx, fy, cx, cy
    # tracking clips
    tracks_world: Optional[np.ndarray] = None   # (T, N, 3), in the camera of frame 0
    query_uv: Optional[np.ndarray] = None       # (N, 2), pixel position in frame 0
    visibility: Optional[np.ndarray] = None     # (T, N)
    # reconstruction clips
    points_world: Optional[np.ndarray] = None   # (T, H, W, 3), in the camera of frame 0
    depth: Optional[np.ndarray] = None          # (T, H, W)


def _decode_frames(jpeg_bytes):
    frames = []
    for b in jpeg_bytes:
        bgr = cv2.imdecode(np.frombuffer(b, np.uint8), flags=cv2.IMREAD_UNCHANGED)
        frames.append(PIL.Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    return frames


def _cam2world_first_frame(extrinsics_w2c, T):
    """Camera-to-world transforms with the world being the camera of frame 0."""
    if extrinsics_w2c is None:
        return np.tile(np.eye(4), (T, 1, 1))
    w2c = extrinsics_w2c @ np.linalg.inv(extrinsics_w2c[0])
    return np.linalg.inv(w2c)


def load_track_clip(npz_path: str, num_frames: int = None) -> Clip:
    data = np.load(npz_path, allow_pickle=True)
    T = num_frames or len(data["images_jpeg_bytes"])
    frames = _decode_frames(data["images_jpeg_bytes"][:T])
    T = len(frames)
    tracks_cam = data["tracks_XYZ"][:T]
    intrinsics = data["fx_fy_cx_cy"]
    extr = data["extrinsics_w2c"][:T] if "extrinsics_w2c" in data.files else None

    c2w = _cam2world_first_frame(extr, T)
    tracks_world = np.einsum("tij,tnj->tni", c2w[:, :3, :3], tracks_cam) + c2w[:, None, :3, 3]

    fx, fy, cx, cy = intrinsics
    z = tracks_cam[0, :, 2] + 1e-8
    query_uv = np.stack([tracks_cam[0, :, 0] / z * fx + cx, tracks_cam[0, :, 1] / z * fy + cy], axis=-1)

    return Clip(name=os.path.splitext(os.path.basename(npz_path))[0], frames=frames, intrinsics=intrinsics,
                tracks_world=tracks_world, query_uv=query_uv, visibility=data["visibility"][:T])


def load_recon_clip(npz_path: str, num_frames: int = None) -> Clip:
    data = np.load(npz_path, allow_pickle=True)
    T = num_frames or len(data["images_jpeg_bytes"])
    frames = _decode_frames(data["images_jpeg_bytes"][:T])
    T = len(frames)
    depth = data["depth_map"][:T]
    intrinsics = data["fx_fy_cx_cy"]
    extr = data["extrinsics_w2c"][:T] if "extrinsics_w2c" in data.files else None

    H, W = depth.shape[1:]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    fx, fy, cx, cy = intrinsics
    points_cam = np.stack([(u - cx) * depth / fx, (v - cy) * depth / fy, depth], axis=-1)
    c2w = _cam2world_first_frame(extr, T)
    points_world = np.einsum("tij,thwj->thwi", c2w[:, :3, :3], points_cam) + c2w[:, None, None, :3, 3]

    return Clip(name=os.path.splitext(os.path.basename(npz_path))[0], frames=frames, intrinsics=intrinsics,
                points_world=points_world, depth=depth)
