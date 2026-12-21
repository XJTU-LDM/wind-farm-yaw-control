"""Loading and deterministic inference for the three frozen CPA policies."""

from pathlib import Path
import numpy as np
import torch

from .model import SharedActor
from .settings import C, ROOT, SEEDS


def save_actor(actor, path):
    """Export tensors only. Keep the original state-dict names, shapes and dtypes."""
    arrays = {k: v.detach().cpu().numpy() for k, v in actor.state_dict().items()}
    with Path(path).open("xb") as f:
        np.savez_compressed(f, **arrays)


def read_actor(path, device="cpu"):
    """Load a numerical NPZ state dict, including a newly trained actor."""
    actor = SharedActor()
    with np.load(path, allow_pickle=False) as a:
        tensors = {name: torch.from_numpy(a[name]) for name in a.files}
    for k, expected in actor.state_dict().items():
        if (
            tensors[k].dtype != expected.dtype
            or tensors[k].shape != expected.shape
            or not torch.isfinite(tensors[k]).all()
        ):
            raise ValueError(f"Invalid actor tensor {k}")
    actor.load_state_dict(tensors, strict=True)
    return actor.to(device).eval().requires_grad_(False)


def frozen_actor(seed, device="cpu"):
    if seed not in SEEDS:
        raise ValueError(f"Expected one of {SEEDS}")
    return read_actor(ROOT / "weights" / f"actor_{seed}.npz", device)


@torch.inference_mode()
def predict(actor, observations, elapsed_s):
    """Return normalized continuous offsets. Each batch row is one complete farm state."""
    device = actor.node_order.device
    x = torch.as_tensor(observations, device=device, dtype=torch.float32)
    t = torch.as_tensor(
        np.asarray(elapsed_s, dtype=np.float64) / C["main_s"],
        device=device,
        dtype=torch.float32,
    )
    if x.ndim != 3 or tuple(x.shape[1:]) != (9, 64) or t.shape != (len(x),):
        raise ValueError(
            "Expected (batch,9,64) observations and (batch,) elapsed seconds"
        )
    if not torch.isfinite(x).all() or not torch.isfinite(t).all():
        raise ValueError("Non-finite policy inputs")
    return actor.draw(x, t, deterministic=True)[0].cpu().numpy()
