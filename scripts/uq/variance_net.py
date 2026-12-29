#!/usr/bin/env python
"""
Aleatoric variance network (step 2 of the cooperative BNN-VE strategy of Yi & Bessa, 2025,
arXiv:2505.02743), for any architecture in solar_uq.zoo.

With the canonical tuned mean network of the cell FROZEN, a second copy of the architecture, with a
two-output head, is trained on the squared residual r = (mu(x) - y)^2 through a Gamma likelihood;
sigma_a^2(x) = alpha(x) / lambda(x). See src/solar_uq/variance_net.py for the loss and why the
standard Gamma NLL is used. Only daytime samples (y >= day_threshold) are used, after the normaliser
and the tabular statistics are fitted on the whole training manifest, as for the mean network.

    python scripts/uq/variance_net.py --arch fusion_resnet --site uniandes --hours_ahead 3 --seed 42

Output: runs/<arch>_variance/<site>_H<H>_L<L>_P<patch>_seed<seed>_<timestamp>/
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from solar_uq import paths, zoo
from solar_uq.data import make_loader
from solar_uq.provenance import provenance, save_json
from solar_uq.train import seed_everything
from solar_uq.variance_net import aleatoric_variance, gamma_nll_loss, gamma_params, make_variance_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aleatoric variance network on a frozen mean network")
    p.add_argument("--arch", required=True, choices=list(zoo.ARCHS))
    p.add_argument("--site", default="uniandes", choices=["uniandes", "elpaso"])
    p.add_argument("--hours_ahead", type=int, default=6, choices=[1, 3, 6])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--k_neighbors", type=int, default=8, help="convgraph only")
    p.add_argument("--epochs", type=int, default=300,
                   help="sigma(x) modulation emerges late; see scripts/uq/variance_net_validation.py")
    p.add_argument("--patience", type=int, default=40,
                   help="long on purpose: a short one stops before the heteroscedasticity appears")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--day_threshold", type=float, default=20.0)
    return p.parse_args()


def residual_and_gamma(mean_model, var_model, batch, device):
    *x, y = (b.to(device, non_blocking=True) for b in batch)
    with torch.no_grad():
        r = (mean_model(*x) - y) ** 2          # normalised units: keeps the Gamma parameters O(1)
    return r, gamma_params(var_model(*x))


@torch.no_grad()
def mean_nll(mean_model, var_model, loader, device) -> float:
    var_model.eval()
    return float(np.mean([gamma_nll_loss(*g, r).item()
                          for r, g in (residual_and_gamma(mean_model, var_model, b, device) for b in loader)]))


def main() -> None:
    args = parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cell = zoo.canonical_run(args.arch, args.site, args.hours_ahead, args.seed)
    bp = cell["best_params"]
    print(f"\nVARIANCE NET | {args.arch} {args.site} h{args.hours_ahead} seed{args.seed} dev={dev} "
          f"| mean net {cell['run_dir'].name}")
    D = zoo.build_data(args.arch, args.site, args.hours_ahead, args.seed, args.patch, args.k_neighbors,
                       args.day_threshold, day_only=True)
    norm, L = D["normalizer"], D["L"]
    ds = {k: D[k] for k in ("train", "val", "test")}
    print(f"  daytime samples (y >= {args.day_threshold:g}): " + " | ".join(f"{k} {len(d)}" for k, d in ds.items()))

    seed_everything(args.seed)
    bs = int(bp.get("batch_size", 32))
    tl = make_loader(ds["train"], bs, shuffle=True, num_workers=zoo.loader_workers(args.arch), seed=args.seed, device=dev)
    vl = make_loader(ds["val"], bs, shuffle=False, num_workers=0, seed=args.seed, device=dev)
    te = make_loader(ds["test"], bs, shuffle=False, num_workers=0, seed=args.seed, device=dev)

    mean_model = zoo.load_canonical(args.arch, cell, D, args.patch, args.k_neighbors, dev)
    for q in mean_model.parameters():
        q.requires_grad_(False)
    var_model = make_variance_model(
        zoo.build_model(args.arch, bp, args.patch, L, D["d_tab"], args.k_neighbors, D["bands"])).to(dev)
    opt = torch.optim.Adam(var_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    H = args.hours_ahead * 6
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    run_dir = paths.RUNS / f"{args.arch}_variance" / f"{args.site}_H{H}_L{L}_P{args.patch}_seed{args.seed}_{stamp}"
    run_dir.mkdir(parents=True)

    best, best_epoch, left, log, t_total = float("inf"), 0, args.patience, [], time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        var_model.train()
        losses = []
        for batch in tl:
            r, (alpha, lam) = residual_and_gamma(mean_model, var_model, batch, dev)
            loss = gamma_nll_loss(alpha, lam, r)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(var_model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        val = mean_nll(mean_model, var_model, vl, dev)
        log.append(dict(epoch=epoch, train_gamma_nll=float(np.mean(losses)), val_gamma_nll=val,
                        epoch_seconds=time.time() - t0))
        print(f"[{epoch:03d}/{args.epochs}] train_nll={log[-1]['train_gamma_nll']:.4f} val_nll={val:.4f} "
              f"({log[-1]['epoch_seconds']:.1f}s)", flush=True)
        if val < best - 1e-4:
            best, best_epoch, left = val, epoch, args.patience
            torch.save({"model_state": var_model.state_dict(), "epoch": epoch}, run_dir / "best_variance_model.pt")
        else:
            left -= 1
            if left <= 0:
                print(f"Early stopping at epoch {epoch} (best={best_epoch})")
                break

    var_model.load_state_dict(torch.load(run_dir / "best_variance_model.pt", map_location=dev)["model_state"])
    var_model.eval()
    abs_resid, sigma_a = [], []
    with torch.no_grad():
        for batch in te:
            x = [b.to(dev) for b in batch[:-1]]
            mu = norm.denormalize(mean_model(*x).cpu().numpy())
            y = norm.denormalize(batch[-1].numpy())
            # sigma_a^2 is learned in normalised units: sigma_a in W/m^2 = std * sqrt(sigma2)
            s2 = aleatoric_variance(*gamma_params(var_model(*x)))
            abs_resid.append(np.abs(mu - y))
            sigma_a.append((float(norm.std) * torch.sqrt(s2)).cpu().numpy())
    abs_resid, sigma_a = np.concatenate(abs_resid), np.concatenate(sigma_a)
    corr = float(np.corrcoef(abs_resid, sigma_a)[0, 1]) if len(abs_resid) > 1 else float("nan")
    test_nll = mean_nll(mean_model, var_model, te, dev)

    summary = dict(
        provenance=provenance(), run_name=run_dir.name, method="variance_net", arch=args.arch,
        site=args.site, hours_ahead=args.hours_ahead, seed=args.seed, source_runs={args.seed: cell["run_dir"].name},
        day_threshold=args.day_threshold,
        protocol=dict(epochs=args.epochs, patience=args.patience, lr=args.lr,
                      weight_decay=args.weight_decay, batch_size=bs),
        best_epoch=best_epoch, best_val_gamma_nll=best, train_seconds_total=time.time() - t_total,
        test=dict(gamma_nll=test_nll, sigma_a_mean=float(sigma_a.mean()), sigma_a_std=float(sigma_a.std()),
                  abs_residual_mean=float(abs_resid.mean()), corr_sigma_a_vs_abs_residual=corr),
    )
    (run_dir / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    save_json(run_dir / "summary.json", summary)
    print(f"\nDone. sigma_a mean={sigma_a.mean():.2f} W/m^2 | corr(sigma_a, |residual|)={corr:.3f} "
          f"| test_gamma_nll={test_nll:.4f}\nSaved -> {run_dir}")


if __name__ == "__main__":
    main()
