"""The architectures of the study: how to build each one and the data it reads.

Every script that trains, scores or samples a network goes through this module, so adding an
architecture is one label, one branch of build_data, one of build_model and one search space
(scripts/tuning/tune.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate

from solar_uq import paths
from solar_uq.data import (
    GraphSeqDataset, NeighborPoolDataset, PatchMeanDataset, PatchSeqDataset, TargetNormalizer, make_loader,
    read_history_steps_from_manifest,
)
from solar_uq.ground import ground_record
from solar_uq.input_std import InputStd
from solar_uq.loaders import FEATURES, FusionGraphSeqDataset, FusionPatchSeqDataset, SurfaceSeqDataset, compute_tab_stats
from solar_uq.metrics import DAY_GHI, eval_persistence
from solar_uq.run_select import canonical_run, variance_run
from solar_uq.train import collect_predictions
from solar_uq.variance_net import make_variance_model

ARCHS = {                     # name of the family under runs/ -> label in tables and figures
    "surface_only":     "Surface-only LSTM",
    "surface_mlp":      "Surface-only MLP",                 # FlatMLP on the surface record instead of the images
    "mlp":              "FlatMLP",
    "resnet":           "ResNet-LSTM",
    "graphsage":        "GraphSAGE-LSTM",
    "graphsage_fixed":  "GraphSAGE-LSTM (fixed graph)",     # ablation: 8-neighbour grid instead of the tuned graph
    "convgraph":        "ConvGraph-LSTM",
    "fusion_resnet":    "Fusion ResNet-LSTM",
    "fusion_graphsage": "Fusion GraphSAGE-LSTM",
}
RELOAD_TOLERANCE = 0.5                  # W/m2 between a saved forecast and its repetition on another device
SURFACE_ONLY = ("surface_only", "surface_mlp")
FUSIONS = ("fusion_resnet", "fusion_graphsage")
IMAGE_ONLY = tuple(a for a in ARCHS if a not in SURFACE_ONLY + FUSIONS)
IN_MEMORY = (*SURFACE_ONLY, "mlp")      # datasets held as tensors: loader workers only slow them down


def loader_workers(arch: str, training: bool = True) -> int:
    """One number for every tool: the training draws of the ConvGraph tiles depend on it.

    ConvGraph reads nine windows per image, and with fewer processes the card waits for them. For the other
    networks validation is a small part of an epoch, and each process costs about 0.7 GB of RAM.
    """
    if arch == "convgraph":
        return 6 if training else 4
    return 2 if training and arch not in IN_MEMORY else 0


def build_data(arch: str, site: str, hours: int, seed: int, patch: int = 16,
               k_neighbors: int = 8, day_threshold: float = DAY_GHI, day_only: bool = False,
               extra: pd.DataFrame | None = None) -> dict:
    """Datasets, input statistics, normaliser and persistence baselines of a cell.

    day_only keeps the samples with y >= day_threshold in the three datasets. The normaliser and
    the tabular statistics still come from the whole training manifest, as for the mean models.
    extra adds a dataset of that name with other samples, given as rows of a manifest.
    A rehearsal keeps a few samples of each split (paths.rehearsal_draw).
    """
    cell = paths.manifest_dir(site, hours)
    mans = {k: pd.read_parquet(cell / f"manifest_{k}.parquet")
            for k in ("train", "val", "test")}
    L = read_history_steps_from_manifest(mans["train"])
    normalizer = TargetNormalizer.from_train(mans["train"]["y"].astype(float).to_numpy())
    split = mans if extra is None else {**mans, "extra": extra}
    if day_only:
        split = {k: m[m["y"] >= day_threshold].reset_index(drop=True) for k, m in split.items()}
    if paths.REHEARSAL:
        split = {k: paths.rehearsal_draw(k, m) for k, m in split.items()}

    patches, d_tab = paths.patch_dir(site, patch), 0
    if arch not in IMAGE_ONLY:
        stats = compute_tab_stats(mans["train"], normalizer, site)
        d_tab = len(FEATURES)
    if arch in SURFACE_ONLY:
        mk = lambda k, m: SurfaceSeqDataset(m, normalizer, site, stats)
    elif arch == "fusion_resnet":
        mk = lambda k, m: FusionPatchSeqDataset(m, patches, normalizer, site, stats)
    elif arch == "fusion_graphsage":
        mk = lambda k, m: FusionGraphSeqDataset(m, patches, normalizer, site, stats)
    elif arch == "convgraph":
        mk = lambda k, m: NeighborPoolDataset(m, patches, paths.neighbor_pool_dir(site), normalizer, k_neighbors,
                                              fixed_draw=k != "train")
    elif arch in ("graphsage", "graphsage_fixed"):
        mk = lambda k, m: GraphSeqDataset(m, patches, normalizer)
    elif arch == "mlp":
        mk = lambda k, m: PatchMeanDataset(m, patches, normalizer)
    elif arch == "resnet":
        mk = lambda k, m: PatchSeqDataset(m, patches, normalizer)
    else:
        raise ValueError(f"unknown architecture: {arch}")

    ground = ground_record(site)
    return dict(
        {k: mk(k, m) for k, m in split.items()}, normalizer=normalizer, L=L, d_tab=d_tab,
        bands=json.loads((cell / "dataset_meta.json").read_text())["bands"],
        origins={k: pd.DatetimeIndex(pd.to_datetime(m["t_label"], utc=True)) for k, m in split.items()},
        baseline_val=eval_persistence(split["val"], ground, day_threshold),
        baseline_test=eval_persistence(split["test"], ground, day_threshold),
    )


def build_model(arch: str, bp: dict, patch: int, L: int, d_tab: int = 0,
                k_neighbors: int = 8, bands: dict | None = None) -> torch.nn.Module:
    """Instantiate an architecture from the parameters its search chose (on CPU).

    Every architecture that reads images gets the same standardisation of the bands in front
    (solar_uq.input_std). A model that is going to be trained needs ``bands``, from build_data; one
    that is going to load a checkpoint takes them from it.
    """
    model = _bare_model(arch, bp, patch, L, d_tab, k_neighbors)
    return model if arch in SURFACE_ONLY else InputStd(model, bands)


def _bare_model(arch: str, bp: dict, patch: int, L: int, d_tab: int, k_neighbors: int) -> torch.nn.Module:
    if arch == "surface_only":
        from solar_uq.models.surface_only_lstm import SurfaceOnlyLSTM
        return SurfaceOnlyLSTM(d_tab=d_tab, emb_dim=bp["emb_dim"], hidden_t=bp["hidden_t"],
                               n_lstm_layers=bp["n_lstm_layers"], dropout=bp["dropout"])
    if arch in ("mlp", "surface_mlp"):
        from solar_uq.models.mlp import FlatMLP
        return FlatMLP(L=L, C=d_tab if arch == "surface_mlp" else 16, n_layers=bp["n_layers"], hidden_dim=bp["hidden_dim"],
                       dropout=bp.get("dropout", 0.0))
    if arch in ("resnet", "fusion_resnet"):
        kw = dict(in_ch=16, base=bp["base"], emb_dim=bp["emb_dim"], hidden_t=bp["hidden_t"],
                  dropout=bp.get("dropout", 0.0), n_lstm_layers=bp.get("n_lstm_layers", 1))
        if arch == "resnet":
            from solar_uq.models.resnet_lstm import ResNetLSTM
            return ResNetLSTM(**kw)
        from solar_uq.models.fusion.fusion_resnet_lstm import FusionResNetLSTM
        return FusionResNetLSTM(d_tab=d_tab, tab_hidden=bp.get("tab_hidden", 64), **kw)
    if arch in ("graphsage", "graphsage_fixed", "fusion_graphsage"):
        from solar_uq.models.graphsage_lstm import GraphSAGE_LSTM, grid_adjacency
        adjacency = grid_adjacency(patch, 8, weighted=False) if arch == "graphsage_fixed" \
            else grid_adjacency(patch, bp["k_neighbors"])
        kw = dict(in_dim=16, hidden_g=bp["hidden_g"], n_sage_layers=bp["n_sage_layers"],
                  hidden_t=bp["hidden_t"], n_lstm_layers=bp.get("n_lstm_layers", 1),
                  dropout_head=bp.get("dropout_head", 0.0), concat_agg=bp.get("concat_agg", True))
        if arch != "fusion_graphsage":
            return GraphSAGE_LSTM(adjacency, **kw)
        from solar_uq.models.fusion.fusion_graphsage_lstm import FusionGraphSAGE_LSTM
        return FusionGraphSAGE_LSTM(adjacency, d_tab=d_tab, tab_hidden=bp.get("tab_hidden", 64), **kw)
    if arch == "convgraph":
        from solar_uq.models.convgraph_lstm import ConvGraphLSTM
        return ConvGraphLSTM(
            in_ch=16, k_neighbors=k_neighbors, base_c=bp["base_c"], emb_c=bp["emb_c"],
            base_n=bp["base_n"], emb_n=bp["emb_n"], hidden_g=bp["hidden_g"],
            n_sage_layers=bp["n_sage_layers"], concat_agg=bp["concat_agg"],
            hidden_t=bp["hidden_t"], n_lstm_layers=bp["n_lstm_layers"], dropout=bp["dropout"])
    raise ValueError(f"unknown architecture: {arch}")


def freeze_inputs(train) -> None:
    """Give each training sample of ConvGraph the same tiles every time. SGLD samples the posterior given a
    data set, and inputs drawn again at every step would not be one."""
    if hasattr(train, "fixed_draw"):
        train.fixed_draw = True


def tuned_dropout(bp: dict) -> float:
    return float(bp.get("dropout", bp.get("dropout_head", 0.0)))


def load_state(model: torch.nn.Module, ckpt: Path) -> None:
    """Load the weights of a checkpoint written by scripts/tuning/tune.py or by the uncertainty tools."""
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model_state"])


@torch.no_grad()
def load_canonical(arch: str, cell: dict, D: dict, patch: int = 16, k_neighbors: int = 8, device: str = "cpu") -> torch.nn.Module:
    """The tuned model of a cell, in evaluation mode, once it has repeated the test forecasts its run saved.

    Every uncertainty tool starts here. A checkpoint that belongs to another configuration, other data or
    another version of the code gives other forecasts, and stops the tool before it computes anything.
    """
    model = build_model(arch, cell["best_params"], patch, D["L"], D["d_tab"], k_neighbors)
    load_state(model, cell["ckpt"])
    model.to(device).eval()
    saved = np.load(cell["run_dir"] / "test_pred.npz")
    row = pd.Series(np.arange(len(saved["t"])), index=pd.DatetimeIndex(saved["t"]).as_unit("ns"))
    here = D["origins"]["test"].tz_localize(None).as_unit("ns")
    pick = np.unique(np.linspace(0, len(here) - 1, min(256, len(here))).round().astype(int))
    if paths.REHEARSAL:                  # each tool draws its own few samples
        pick = pick[here[pick].isin(row.index)]
    rows = row[here[pick]].to_numpy()
    *xs, y = default_collate([D["test"][int(i)] for i in pick])
    same_y = np.allclose(D["normalizer"].denormalize(y.numpy()), saved["y"][rows], atol=0.01)
    # In small batches: a job must not need more memory for this check than for its work.
    yhat = torch.cat([model(*(x.to(device) for x in part)).cpu() for part in zip(*(x.split(64) for x in xs))])
    gap = np.abs(D["normalizer"].denormalize(yhat.numpy()) - saved["yhat"][rows]).max()
    if not same_y or gap > RELOAD_TOLERANCE:
        raise SystemExit(f"{arch}/{cell['run_dir'].name}: the reloaded model does not repeat its saved test forecasts "
                         f"(largest gap {gap:.2f} W/m2, same targets: {same_y})")
    return model


def load_variance(arch: str, cell: dict, D: dict, patch: int = 16, k_neighbors: int = 8, device: str = "cpu") -> tuple[torch.nn.Module, dict]:
    """The variance network fitted on the canonical model of a cell, in evaluation mode, and its run."""
    run = variance_run(arch, cell["site"], cell["hours"], cell["seed"])
    if run is None:
        raise SystemExit(f"NO_VARIANCE {arch} {cell['site']} h{cell['hours']} s{cell['seed']}: no variance network "
                         f"fitted on {cell['run_dir'].name}; train it with scripts/uq/variance_net.py")
    net = make_variance_model(build_model(arch, cell["best_params"], patch, D["L"], D["d_tab"], k_neighbors))
    load_state(net, run["run_dir"] / "best_variance_model.pt")
    return net.to(device).eval(), run


@torch.no_grad()
def member_test_predictions(arch: str, site: str, hours: int, seeds, patch: int = 16, k_neighbors: int = 8,
                            day_threshold: float = DAY_GHI, device: str = "cpu", heads=None) -> dict:
    """Test predictions (W/m^2) of the canonical tuned model of each seed, for ensembles.

    `heads`, if given, maps a seed to an extra model fed the same inputs (a variance net); its raw
    outputs are returned too.
    """
    D = build_data(arch, site, hours, 0, patch, k_neighbors, day_threshold)
    loader = make_loader(D["test"], 64, shuffle=False, num_workers=loader_workers(arch, training=False), seed=0, device=device)
    out = dict(y=None, mu={}, raw={}, cells={}, persistence_test=D["baseline_test"], L=D["L"], normalizer=D["normalizer"])
    for s in seeds:
        cell = canonical_run(arch, site, hours, s)
        model = load_canonical(arch, cell, D, patch, k_neighbors, device)
        out["y"], out["mu"][s] = collect_predictions(model, loader, D["normalizer"], device)
        out["cells"][s] = cell
        if heads:
            head = heads(s, cell, D)
            out["raw"][s] = torch.cat([head(*(x.to(device) for x in xs)).cpu() for *xs, _ in loader])
    return out
