import numpy as np
import torch
from hydra.utils import instantiate


def load_vocoder(path):
    with torch.serialization.safe_globals(
        [np._core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]
    ):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    training = checkpoint["config"]
    generator = instantiate(training["model"]["generator"]).eval()
    generator.load_state_dict(
        {
            key.removeprefix("generator."): value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("generator.")
        }
    )
    return generator, training["mel"]
