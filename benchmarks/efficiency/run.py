"""Runtime efficiency: throughput and peak GPU memory for producing both world-space point maps
and world-space tracks of a clip, against the number of views.

    python -m benchmarks.efficiency.run --method flow4rt --weights checkpoints/flow4rt.safetensors

Protocol of the paper (Tab. 9, Fig. 6): the first N frames of the WorldTrack clip
po_mini/dancingroom1_3rd1_18 at stride 1, for N in 8..128. Each method's `prepare` (decoding,
resizing, normalization, copy to the GPU) runs untimed, once per clip length; its `run` (from the
model input to both outputs on the GPU) is timed as the median of `--reps` runs after `--warmup`
untimed ones. Peak memory is the peak reserved by PyTorch's allocator during those runs.
Methods that need separate passes for reconstruction and tracking run all of them in `run`.
"""

import argparse
import json
import os
import platform
import time

import torch

from ..methods import add_method_args, get_method
from ..worldtrack.data import load_track_clip

GB = 1024 ** 3


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", default="flow4rt")
    parser.add_argument("--input", default="data/worldtrack_release/po_mini/dancingroom1_3rd1_18.npz",
                        help="WorldTrack clip whose first frames are used")
    parser.add_argument("--views", default="8,16,32,64,128", help="comma-separated clip lengths")
    parser.add_argument("--reps", type=int, default=5, help="timed runs per clip length")
    parser.add_argument("--warmup", type=int, default=2, help="untimed runs per clip length")
    parser.add_argument("--output_dir", default=None, help="default: outputs/efficiency/<method>")
    args, _ = parser.parse_known_args()
    add_method_args(parser, args.method)
    args = parser.parse_args()
    args.output_dir = args.output_dir or os.path.join("outputs", "efficiency", args.method)
    return args


def split(method):
    """(prepare, run) of a method; without the split, its whole `predict` is timed."""
    if hasattr(method, "prepare") and hasattr(method, "run"):
        return method.prepare, method.run
    return (lambda frames: frames), method.predict


def time_run(run, inputs, reps, warmup):
    """Median wall-clock seconds of `run(inputs)`, with the GPU synchronized around each run."""
    for _ in range(warmup):
        run(inputs)
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run(inputs)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2], times


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    views = [int(v) for v in args.views.split(",")]
    frames = load_track_clip(args.input, max(views)).frames
    if len(frames) < max(views):
        raise SystemExit(f"{args.input} has {len(frames)} frames, fewer than {max(views)}")

    method = get_method(args.method)(**vars(args), benchmark="efficiency")
    prepare, run = split(method)
    model = getattr(method, "model", None)
    n_params = sum(p.numel() for p in model.parameters()) if isinstance(model, torch.nn.Module) else None
    print(f"{args.method}: " + (f"{n_params / 1e9:.2f}B parameters, " if n_params else "")
          + f"{torch.cuda.get_device_name()}, torch {torch.__version__}", flush=True)

    rows = []
    for n in views:
        inputs = prepare(frames[:n])
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            median, times = time_run(run, inputs, args.reps, args.warmup)
        except torch.cuda.OutOfMemoryError:
            print(f"{n:4d} views: out of memory, stopping", flush=True)
            rows.append({"views": n, "oom": True})
            break
        finally:
            del inputs
        row = {"views": n, "seconds": median, "times": times, "views_per_s": n / median,
               "peak_reserved_gb": torch.cuda.max_memory_reserved() / GB,
               "peak_allocated_gb": torch.cuda.max_memory_allocated() / GB}
        rows.append(row)
        print(f"{n:4d} views: {median:7.3f} s  {row['views_per_s']:6.1f} views/s  "
              f"{row['peak_reserved_gb']:5.1f} GB", flush=True)

    result = {"method": args.method, "n_params": n_params, "gpu": torch.cuda.get_device_name(),
              "torch": torch.__version__, "host": platform.node(), "input": args.input,
              "reps": args.reps, "warmup": args.warmup, "rows": rows}
    path = os.path.join(args.output_dir, "results.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
