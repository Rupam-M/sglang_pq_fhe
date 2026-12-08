"""Capture the first two-token prefill only. Fixtures are public benchmark prompts."""

from pathlib import Path


def capture(config):
    import numpy as np
    import torch

    def hook(module, inputs, output):
        arrays = {}

        def collect(prefix, value):
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                arrays[prefix] = value.detach().float().cpu().numpy()
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    collect(f"{prefix}{i}", item)

        collect("in", inputs)
        collect("out", output)
        if any(a.ndim >= 2 and a.shape[0] == 2 for a in arrays.values()):
            np.savez(Path(config["folder"]) / (config["name"] + ".npz"), **arrays)

    return hook


def replace_attention(config):
    """Replay one public test fixture at the attention boundary on a single GPU."""
    import numpy as np
    import torch

    def hook(module, inputs, output):
        if output.shape[0] == 2:
            updated = output.clone()
            value = np.load(Path(config["folder"]) / "replay.npy")
            updated[1] = torch.as_tensor(
                value.ravel(), device=output.device, dtype=output.dtype
            )
            return updated

    return hook
