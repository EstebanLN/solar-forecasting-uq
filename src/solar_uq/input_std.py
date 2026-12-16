"""Per-band standardisation of the satellite input, as a wrapper in front of a model.

The tuned models receive the bands in their physical units (reflectances 0-0.2 next to
brightness temperatures 236-287 K). Only GraphSAGE and Fusion GraphSAGE standardise them
inside the model. This wrapper does it for any model, with train-set statistics stored as
buffers, so a saved state dict carries them (keys ``mu``, ``sd``, and ``m.<model keys>``).
"""
import torch

from solar_uq.data import make_loader


class InputStd(torch.nn.Module):
    """Standardise the satellite tensor (B, L, C, H, W) per band, then call the model.

    A second satellite input, ConvGraph's neighbour patches (B, L, K, C, H, W), carries the
    same bands and is standardised with the same statistics. Fusion's tabular input
    (B, L, D) passes through unchanged.
    """

    def __init__(self, model, mu, sd):
        super().__init__()
        self.m = model
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32).reshape(1, 1, -1, 1, 1).clone())
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32).reshape(1, 1, -1, 1, 1).clone())

    def forward(self, x, *rest):
        rest = [(r - self.mu.unsqueeze(2)) / self.sd.unsqueeze(2) if r.dim() == 6 else r for r in rest]
        return self.m((x - self.mu) / self.sd, *rest)


def band_stats(train_ds, n_batches=16, bs=512):
    """Mean and std of each band over ~8k training samples (fixed order, so reproducible)."""
    acc = []
    for i, b in enumerate(make_loader(train_ds, bs, shuffle=True, num_workers=0, seed=0, device="cpu")):
        x = b[0].float()
        acc.append(x.transpose(0, 2).reshape(x.shape[2], -1))
        if i + 1 == n_batches:
            break
    X = torch.cat(acc, 1)
    return X.mean(1), X.std(1).clamp_min(1e-6)


def wrap_like(model, state):
    """Wrap ``model`` in InputStd if ``state`` (a saved state dict) was saved from a wrapped one."""
    if "mu" in state and "sd" in state:
        return InputStd(model, state["mu"].flatten().cpu(), state["sd"].flatten().cpu())
    return model
