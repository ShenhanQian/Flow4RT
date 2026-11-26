"""Method adapters shared by all benchmarks.

An adapter wraps one method behind a common interface:

    method = get_method(name)(**kwargs)   # the `Method` class of benchmarks/methods/<name>.py
        # kwargs: the runner's arguments plus `benchmark` ("worldtrack" or "video_depth_pose"),
        # for methods whose evaluation protocol differs between the benchmarks
    pred = method.predict(frames, crop=False)
        # frames: list of image paths or PIL images of one clip
        # crop: bring the frames to the model's input size by a center crop instead of resizing
    # Query-based methods may also accept `query_uv` (N, 2): the frame-0 pixels (in input-frame
    # coordinates) whose tracks will be evaluated; other pixels of `tracks` may then be NaN.

`pred` is a dict of (T, ...) tensors; the benchmarks use the keys they need:
    tracks      (T, H, W, 3)  frame 0's pixels at the time of frame t, in world coordinates
    points      (T, H, W, 3)  frame t's pointmap in world coordinates
    depth       (T, H, W)     frame t's depth map
    cam2world   (T, 4, 4)     camera-to-world pose of frame t
H, W may differ from the input resolution; the benchmarks rescale as needed.

For the efficiency benchmark, an adapter may split `predict` into
    inputs = method.prepare(frames)   # untimed: decoding, resizing, normalization, copy to the GPU
    pred = method.run(inputs)         # timed: everything from the model input to both outputs
so that only GPU work is timed; without the split, `predict` is timed whole. A method that needs
separate passes for reconstruction and tracking runs all of them in `run`.
"""

import argparse
import importlib
import os

# one module per method in benchmarks/methods/, each defining a `Method` class
METHODS = sorted(f[:-3] for f in os.listdir(os.path.dirname(__file__)) if f.endswith(".py") and f != "__init__.py")


def get_method(name: str):
    if name not in METHODS:
        raise KeyError(f"Unknown method {name}; available: {METHODS}")
    return importlib.import_module(f"benchmarks.methods.{name}").Method


def add_method_args(parser: argparse.ArgumentParser, name: str):
    cls = get_method(name)
    if hasattr(cls, "add_args"):
        cls.add_args(parser)
