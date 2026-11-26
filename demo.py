"""Flow4RT demo: 4D reconstruction and world-space 3D tracks from a video or a folder of frames.

    python demo.py --input path/to/video.mp4 --output_dir outputs/demo
    python demo.py --input path/to/frames/ --max_frames 48 --stride 2

Writes <output_dir>/predictions.npz: images, depth, conf, cam2world, points, tracks
(see flow4rt.inference.predict). To explore it in 4D: python visualize.py <output_dir>/predictions.npz
"""

import argparse
import os

import numpy as np
import torch

from flow4rt.inference import frames_to_tensor, load_model, predict, read_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="video file or directory of images")
    parser.add_argument("--weights", default="checkpoints/flow4rt.safetensors")
    parser.add_argument("--output_dir", default="outputs/demo")
    parser.add_argument("--image_size", type=int, default=518, help="long edge of the model input")
    parser.add_argument("--max_frames", type=int, default=64)
    parser.add_argument("--stride", type=int, default=1, help="temporal subsampling")
    parser.add_argument("--anchor", type=int, default=0, help="frame defining world coordinates and track queries")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    frames = read_frames(args.input, max_frames=args.max_frames, stride=args.stride)
    print(f"{len(frames)} frames of size {frames[0].size}")
    model = load_model(args.weights, device=args.device)
    pred = predict(model, frames_to_tensor(frames, args.image_size), anchor=args.anchor)
    pred = {k: v.cpu().numpy() for k, v in pred.items()}

    os.makedirs(args.output_dir, exist_ok=True)
    np.savez_compressed(os.path.join(args.output_dir, "predictions.npz"), **pred)
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
