"""Low-rank adapters (LoRA, Hu et al. 2022) for SGLD on a frozen network.

Only a set of LoRA adapters on the last layers of the tuned model is sampled and everything
else stays frozen, so the chains explore a low-dimensional subspace around one mode of the
posterior. It also makes them cheap: the input of the first adapted layer is computed once
(``frozen_features``) and each step only runs the head.

Each targeted ``nn.Linear`` becomes

    y = W x + b + (alpha / r) * B (A x)

with W and b frozen at the MAP, A of shape (r, in) and B of shape (out, r). B starts at
zero, so every chain starts exactly at the MAP function and the chains differ only
through the random A and the Langevin noise. The rank is capped at min(in, out): for
the scalar output layer, Linear(h, 1), a rank above 1 only adds a symmetry, since
B A then has rank 1 anyway.

"The last layers" are the last ``n_last`` ``nn.Linear`` modules in registration
order. Every architecture in the zoo ends in the same head,
Linear(h, h) -> ReLU -> Dropout -> Linear(h, 1) (FlatMLP ends in its last Linear
layers), so ``n_last=2`` means the same thing for all of them.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        self.base = base
        self.rank = max(1, min(rank, base.in_features, base.out_features))
        self.scale = (alpha if alpha else self.rank) / self.rank
        w = base.weight
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features, device=w.device, dtype=w.dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank, device=w.device, dtype=w.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))   # same init as the LoRA paper's code

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)


def apply_lora(model: nn.Module, rank: int, n_last: int = 2, alpha: float | None = None) -> list[dict]:
    """Freeze every parameter of ``model`` and wrap its last ``n_last`` Linear layers.

    Returns one record per wrapped layer (name, shape, effective rank)."""
    for p in model.parameters():
        p.requires_grad_(False)
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    if not linears:
        raise ValueError("model has no nn.Linear layer to adapt")
    out = []
    for name, lin in linears[-n_last:]:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrapped = LoRALinear(lin, rank, alpha)
        setattr(parent, child, wrapped)
        out.append({"layer": name, "in": lin.in_features, "out": lin.out_features,
                    "rank": wrapped.rank})
    return out


class Head(nn.Module):
    """What follows the frozen part of a network with adapters, from the first adapted layer to the output."""

    def __init__(self, model: nn.Module):
        super().__init__()
        parents = {name.rpartition(".")[0] for name, m in model.named_modules() if isinstance(m, LoRALinear)}
        parent = model.get_submodule(parents.pop()) if len(parents) == 1 else None
        if not isinstance(parent, nn.Sequential):
            raise ValueError("the adapted layers are not consecutive steps of one nn.Sequential")
        steps = list(parent)
        self.layers = nn.Sequential(*steps[next(i for i, m in enumerate(steps) if isinstance(m, LoRALinear)):])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.layers(h).squeeze(-1)


@torch.no_grad()
def frozen_features(model: nn.Module, head: Head, batches, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(what the first adapted layer receives, targets) for every sample of ``batches``, on the CPU.

    With everything before the adapters frozen, dropout off and BatchNorm fixed, that input never changes,
    so a chain can sample the head on it instead of running the whole network again at every step. The head
    must repeat the output of the network on every batch: it stops otherwise.
    """
    model.eval()
    seen = {}
    hook = head.layers[0].register_forward_pre_hook(lambda _, args: seen.update(h=args[0]))
    features, targets = [], []
    try:
        for *xs, y in batches:
            out = model(*(x.to(device, non_blocking=True) for x in xs))
            h = seen["h"].clone()
            if not torch.allclose(head(h), out, atol=1e-4, rtol=1e-4):
                raise RuntimeError("the head on its stored input does not repeat the network")
            features.append(h.cpu())
            targets.append(y)
    finally:
        hook.remove()
    return torch.cat(features), torch.cat(targets)


class Batches:
    """Minibatches of tensors held in memory, in a new order every epoch if it has a generator."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, batch_size: int, generator: torch.Generator | None = None):
        self.x, self.y, self.batch_size, self.generator = x, y, batch_size, generator

    def __len__(self) -> int:
        return math.ceil(len(self.x) / self.batch_size)

    def __iter__(self):
        order = torch.arange(len(self.x)) if self.generator is None else torch.randperm(len(self.x), generator=self.generator)
        for i in order.split(self.batch_size):
            yield self.x[i.to(self.x.device)], self.y[i.to(self.y.device)]


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if ".lora_A" in n or ".lora_B" in n
            or n.startswith(("lora_A", "lora_B"))]
