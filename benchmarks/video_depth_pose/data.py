"""Video depth and camera pose benchmarks of MonST3R (https://github.com/Junyi42/monst3r).

Sequences, frame folders and ground-truth trajectories come from MonST3R's
`dust3r/eval_metadata.py`. MonST3R evaluates video depth in its `depth_metric.ipynb`; the
ground-truth depth readers and the `depth_evaluation` settings below are copied from that notebook.
Data preparation: see `data/evaluation_script.md` of MonST3R.
"""

import glob
import os
from types import ModuleType
from typing import List

import numpy as np
import PIL.Image

from ..official import load_module

# name: (dataset, task, all sequences?) -- MonST3R evaluates Sintel video depth on all 23
# sequences (--full_seq in its evaluation_script.md) but Sintel pose on its 14-sequence subset.
BENCHMARKS = {
    "sintel_depth": ("sintel", "depth", True),
    "bonn_depth": ("bonn", "depth", False),
    "kitti_depth": ("kitti", "depth", False),
    "sintel_pose": ("sintel", "pose", False),
    "tum_pose": ("tum", "pose", False),
    "scannet_pose": ("scannet", "pose", False),
}


# --------------------------------------------------------------------------------------
# Ground-truth depth (from MonST3R's depth_metric.ipynb)
# --------------------------------------------------------------------------------------

TAG_FLOAT = 202021.25


def sintel_depth_read(filename):
    with open(filename, "rb") as f:
        check = np.fromfile(f, dtype=np.float32, count=1)[0]
        assert check == TAG_FLOAT, f"depth_read:: Wrong tag in depth file (should be {TAG_FLOAT}, is {check})"
        width = np.fromfile(f, dtype=np.int32, count=1)[0]
        height = np.fromfile(f, dtype=np.int32, count=1)[0]
        assert width > 0 and height > 0 and 1 < width * height < 100000000
        return np.fromfile(f, dtype=np.float32, count=-1).reshape((height, width))


def bonn_depth_read(filename):
    depth_png = np.asarray(PIL.Image.open(filename))
    assert np.max(depth_png) > 255  # 16 bit
    depth = depth_png.astype(np.float64) / 5000.0
    depth[depth_png == 0] = -1.0
    return depth


def kitti_depth_read(filename):
    depth_png = np.array(PIL.Image.open(filename), dtype=int)
    assert np.max(depth_png) > 255  # 16 bit
    depth = depth_png.astype(float) / 256.0
    depth[depth_png == 0] = -1.0
    return depth


GT_DEPTH = {
    "sintel": dict(glob="sintel/training/depth/{seq}/*.dpt", read=sintel_depth_read,
                   eval_kwargs=dict(max_depth=70, post_clip_max=70)),
    "bonn": dict(glob="bonn/rgbd_bonn_dataset/rgbd_bonn_{seq}/depth_110/*.png", read=bonn_depth_read,
                 eval_kwargs=dict(max_depth=70)),
    "kitti": dict(glob="kitti/depth_selection/val_selection_cropped/groundtruth_depth_gathered/{seq}/*.png",
                  read=kitti_depth_read, eval_kwargs=dict(max_depth=None)),
}


# --------------------------------------------------------------------------------------
# Sequences and frames (from MonST3R's eval_metadata.py)
# --------------------------------------------------------------------------------------

class Dataset:
    def __init__(self, name: str, data_root: str):
        official = load_module("MonST3R", "dust3r/eval_metadata.py").dataset_metadata[name]

        def rebase(p):  # MonST3R paths are relative to its repository, under data/
            return os.path.join(data_root, p[len("data/"):]) if p else p

        self.name, self.data_root = name, data_root
        self.meta = official
        self.img_path = rebase(official["img_path"])
        self.anno_path = rebase(official.get("anno_path"))

    def sequences(self, all_sequences: bool = False) -> List[str]:
        """As in MonST3R's pose_eval.py: the fixed subset unless `full_seq`."""
        seqs = self.meta.get("seq_list")
        if all_sequences or self.meta.get("full_seq") or seqs is None:
            seqs = [s for s in os.listdir(self.img_path) if os.path.isdir(os.path.join(self.img_path, s))]
        return sorted(seqs)

    def frames(self, seq: str) -> List[str]:
        d = self.meta["dir_path_func"](self.img_path, seq)
        return sorted(os.path.join(d, f) for f in os.listdir(d))

    def gt_trajectory(self, seq: str):
        """(poses (N, 7) x y z qw qx qy qz, timestamps (N,)), loaded as in MonST3R's pose_eval.py."""
        vo = vo_eval()
        traj_file = self.meta["gt_traj_func"](self.img_path, self.anno_path, seq)
        if self.name == "sintel":
            return vo.load_traj(gt_traj_file=traj_file, stride=1)
        return vo.load_traj(gt_traj_file=traj_file, traj_format=self.meta["traj_format"])

    def gt_trajectory_is_finite(self, seq: str) -> bool:
        """Some ScanNet scenes contain -inf poses, which the loader turns into finite garbage."""
        traj_file = self.meta["gt_traj_func"](self.img_path, self.anno_path, seq)
        if self.meta.get("traj_format") in ("replica", "tum"):
            return bool(np.isfinite(np.loadtxt(traj_file, comments="#")).all())
        return True

    def gt_depth_files(self, seq: str) -> List[str]:
        return sorted(glob.glob(os.path.join(self.data_root, GT_DEPTH[self.name]["glob"].format(seq=seq))))


def vo_eval():
    return load_module("MonST3R", "dust3r/utils/vo_eval.py")


def depth_eval():
    """MonST3R's dust3r/depth_eval.py, without the model code it imports but we do not use."""
    class _Unused(ModuleType):
        def __getattr__(self, name):
            return None

    metadata = load_module("MonST3R", "dust3r/eval_metadata.py")
    stubs = {n: _Unused(n) for n in ["dust3r", "dust3r.image_pairs", "dust3r.inference", "dust3r.utils",
                                     "dust3r.utils.image"]}
    stubs["dust3r.eval_metadata"] = metadata
    return load_module("MonST3R", "dust3r/depth_eval.py", stubs=stubs)
