"""Per-band standardisation of the satellite input, in front of every model that reads images.

The bands come in physical units (reflectances of 0 to 1 next to brightness temperatures of 200 to
300 K). The wrapper standardises them with the statistics of the training images, which
scripts/data/build_manifests.py stores with the manifests, and keeps them as buffers, so a checkpoint
carries the ones it was trained with.
"""
import torch


class InputStd(torch.nn.Module):
    """Standardise the satellite input per band, then call the model.

    The satellite input comes as patches (B, L, C, H, W) or, for the graph models, as pixel
    nodes (B, L, N, C) with the bands last. ConvGraph's neighbour patches (B, L, K, C, H, W)
    carry the same bands and get the same statistics; they come as int16 counts followed by their
    calibration (B, L, 2, C), and are converted here to physical units. Every other input (the surface features of
    the fusion models, the tile positions of ConvGraph) passes through unchanged.

    Without ``bands`` the statistics are NaN until a checkpoint fills them in: a model that was
    given neither predicts NaN instead of a plausible number.
    """

    def __init__(self, inner: torch.nn.Module, bands: dict | None = None):
        super().__init__()
        self.inner = inner
        nan = [float("nan")] * 16
        for name, values in (("mu", bands["mean"] if bands else nan), ("sd", bands["std"] if bands else nan)):
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32).reshape(1, 1, -1, 1, 1))

    def _std(self, t):
        if t.dim() == 5:
            return (t - self.mu) / self.sd
        if t.dim() == 6:
            return (t - self.mu.unsqueeze(2)) / self.sd.unsqueeze(2)
        return (t - self.mu.flatten()) / self.sd.flatten()          # nodes (B, L, N, C)

    def forward(self, x, *rest):
        if rest and rest[0].dtype == torch.int16:                   # ConvGraph's tiles, as counts (B, L, K, C, H, W)
            counts, calibration, *rest = rest
            scale, offset = calibration[:, :, :, None, :, None, None].unbind(2)
            rest = counts.float() * scale + offset, *rest
        return self.inner(self._std(x), *[self._std(r) if r.dim() == 6 else r for r in rest])
