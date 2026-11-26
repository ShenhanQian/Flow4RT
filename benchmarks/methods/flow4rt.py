from typing import Dict, List, Union

import PIL.Image
import torch

from flow4rt.inference import frames_to_tensor, load_model, predict, read_frames


class Method:
    """Flow4RT: all frames in one forward pass, anchored on frame 0."""

    @staticmethod
    def add_args(parser):
        parser.add_argument("--weights", default="checkpoints/flow4rt.safetensors")
        parser.add_argument("--image_size", type=int, default=518, help="long edge of the model input")
        parser.add_argument("--no_amp", action="store_true", help="run in float32")

    def __init__(self, weights: str, image_size: int = 518, no_amp: bool = False, device: str = "cuda", **_):
        self.model = load_model(weights, device=device)
        self.image_size = image_size
        self.amp = not no_amp

    def prepare(self, frames: List[Union[str, PIL.Image.Image]], crop: bool = False) -> torch.Tensor:
        """Resized and normalized frames on the GPU: the model input."""
        device = next(self.model.parameters()).device
        return frames_to_tensor(read_frames(frames), self.image_size, crop=crop).to(device)

    @torch.no_grad()
    def run(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Reconstruction and tracks in one forward pass."""
        out = predict(self.model, images, anchor=0, amp=self.amp)
        return {k: out[k] for k in ["tracks", "points", "depth", "cam2world", "conf"]}

    def predict(self, frames: List[Union[str, PIL.Image.Image]], crop: bool = False) -> Dict[str, torch.Tensor]:
        return self.run(self.prepare(frames, crop=crop))
