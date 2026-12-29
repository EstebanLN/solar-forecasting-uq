"""SGLD optimizer — Welling & Teh (2011), "Bayesian Learning via Stochastic Gradient Langevin Dynamics".

Update rule per parameter at step t:
    θ_{t+1} = θ_t  -  lr * (∇loss + weight_decay * θ_t)  +  N(0, 2·lr)

At sufficiently small lr, the Markov chain samples from
    p(θ | D) ∝ exp(-loss(θ)) · N(0, 1/weight_decay)
i.e., a Gaussian posterior (L2 prior) given MSE likelihood.

Design notes:
- AMP is NOT used: noise injection must happen in the same numerical regime as
  the gradient, so we operate entirely in fp32.
- Step-size schedule: for a chain that CONVERGES to the posterior without a
  Metropolis correction, Welling & Teh (2011) require a decreasing step size
  ε_t with Σε_t = ∞ and Σε_t² < ∞. The polynomial schedule
  ε_t = ε_0 (1 + t/t₀)^(-γ) with γ ∈ (0.5, 1] satisfies both (default,
  ``schedule="poly"``); it decays slowly enough that the chain keeps exploring
  (Σε = ∞) while the accumulated noise stays finite (Σε² < ∞). A geometric
  decay (``schedule="geom"``) is kept only for backward compatibility — it has
  Σε_t < ∞, so it freezes the chain too fast to sample the posterior and is NOT
  a valid W&T schedule. A constant step (no lr_final) random-walks off the mode.
- weight_decay is the precision of the zero-mean Gaussian prior (variance 1/weight_decay). It is
  NOT the Adam weight_decay tuned by Optuna, which lives on the scale of a mean loss.
- n_train scaling: the CALLER must hand in the negative log-posterior, i.e.
  loss = likelihood_scale(N, sigma^2) * MSE_minibatch, together with
  weight_decay = prior precision. An earlier version of this note claimed the learning rate could
  "absorb" the factor N. That is wrong: Langevin dynamics
  dtheta = -grad U dt + sqrt(2) dW has stationary distribution exp(-U) for ANY
  step size, so epsilon controls discretisation error and mixing speed but not
  the target distribution. Feeding a mean-reduced MSE therefore samples a
  distribution whose likelihood term is under-weighted by a factor N (here
  ~5.5e4), which is close to the prior rather than the posterior -- the chain
  then wanders, as observed. Any code that samples must take the factor from
  likelihood_scale; tests/test_sgld.py runs both sampling loops against a known
  posterior and fails without it.
- Preconditioning (``precond=True``, pSGLD; Li, Chen, Carlson & Carin 2016,
  "Preconditioned SGLD for Deep Neural Networks"): a diagonal preconditioner
  G = 1 / (lambda + sqrt(V)), with V an exponential moving average of the
  squared gradient of U (RMSprop), so the update becomes
      θ_{t+1} = θ_t - ε G ∇U + N(0, 2 ε G).
  Plain SGLD uses one step for every coordinate, so when the posterior is
  stretched (badly scaled inputs, very different curvature per layer) the
  stable step is set by the stiffest direction and the flat ones barely move.
  With G ~ H^{-1/2} near the mode the effective condition number drops to its
  square root. A G that keeps changing needs a correction term Γ(θ) that pSGLD
  drops, which biases the chain; here V adapts only for the first
  ``precond_freeze`` steps (run it within burn-in) and is then fixed, so Γ = 0
  exactly and the chain is plain Langevin in a rescaled metric with the same
  target. ε is no longer comparable with plain SGLD: under G the drift moves
  each coordinate by about ε per step, whatever the scale of its gradient.
"""
from __future__ import annotations

import torch


def likelihood_scale(n_train: int, sigma2: float = 1.0) -> float:
    """Factor that turns a mean-reduced minibatch MSE into an unbiased estimate of the negative
    log-likelihood of the whole training set, for Gaussian noise of variance ``sigma2`` in the
    units of the target."""
    return n_train / (2.0 * sigma2)


def sampling_mode(model: torch.nn.Module) -> None:
    """Make the network the deterministic function of its weights whose posterior is sampled: dropout off,
    and BatchNorm with the running statistics of the starting model instead of those of each minibatch.
    The recurrent layers stay in training mode, which cuDNN needs to compute their gradients."""
    model.train()
    for m in model.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.modules.batchnorm._BatchNorm)):
            m.eval()
        elif isinstance(m, torch.nn.LSTM):
            m.dropout = 0.0


class SGLD(torch.optim.Optimizer):
    """Stochastic Gradient Langevin Dynamics optimizer.

    Args:
        params:        model parameters (same interface as any torch Optimizer)
        lr:            SGLD step size ε, on the scale of the full negative log-posterior (the
                       protocol decays 1e-8 -> 1e-9 on the predictive networks).
        precond:       pSGLD diagonal preconditioner (see module docstring).
        precond_alpha: EMA decay of the squared gradient.
        precond_lambda: floor added to sqrt(V).
        precond_freeze: steps after which V stops adapting (None = never; then
                       the dropped Γ term biases the chain).
        weight_decay:  Gaussian prior precision (see module docstring).
    """

    def __init__(self, params, lr: float = 1e-5, weight_decay: float = 0.0,
                 lr_final: float | None = None, total_steps: int | None = None,
                 schedule: str = "poly", gamma: float = 0.55, precond: bool = False,
                 precond_alpha: float = 0.99, precond_lambda: float = 1e-5,
                 precond_freeze: int | None = None):
        if lr <= 0:
            raise ValueError(f"lr must be positive, got {lr}")
        if schedule not in ("poly", "geom"):
            raise ValueError(f"schedule must be 'poly' or 'geom', got {schedule!r}")
        if not (0.5 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0.5, 1] for Sum eps=inf, Sum eps^2<inf, got {gamma}")
        # Decreasing step size (Welling & Teh 2011). If lr_final/total_steps are
        # given we decay lr -> lr_final over total_steps; else behave as a
        # constant step. schedule="poly" is the valid W&T schedule (see module
        # docstring); "geom" is kept only for backward compatibility.
        defaults = dict(lr=lr, weight_decay=weight_decay, lr_final=lr_final,
                        total_steps=total_steps, schedule=schedule, gamma=gamma)
        self.precond = precond
        self.precond_alpha = precond_alpha
        self.precond_lambda = precond_lambda
        self.precond_freeze = precond_freeze
        super().__init__(params, defaults)
        self._t = 0

    def _lr_at(self, group) -> float:
        lr, lr_final, total = group["lr"], group["lr_final"], group["total_steps"]
        if lr_final is None or total is None or total <= 0:
            return lr
        if group["schedule"] == "geom":
            frac = min(self._t / float(total), 1.0)
            return float(lr * (lr_final / lr) ** frac)   # geometric (Sum eps<inf; not W&T)
        # Polynomial Robbins-Monro schedule: eps_t = lr * (1 + t/t0)^(-gamma),
        # with t0 solved so eps(total_steps) = lr_final. For gamma in (0.5, 1]
        # this satisfies Sum eps = inf and Sum eps^2 < inf (Welling & Teh 2011).
        gamma = group["gamma"]
        ratio = (lr / lr_final) ** (1.0 / gamma)         # = (1 + total/t0)
        t0 = total / (ratio - 1.0)
        t = min(self._t, total)
        return float(lr * (1.0 + t / t0) ** (-gamma))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = self._lr_at(group)
            wd = group["weight_decay"]
            noise_std = (2.0 * lr) ** 0.5  # N(0, 2ε) per Welling & Teh

            for p in group["params"]:
                if p.grad is None:
                    continue
                d_p = p.grad.data
                if wd != 0.0:
                    # Gaussian prior gradient: -∇log p(θ) = weight_decay * θ
                    d_p = d_p + wd * p.data
                if self.precond:
                    st = self.state[p]
                    if "v" not in st:
                        st["v"] = d_p * d_p
                    elif self.precond_freeze is None or self._t < self.precond_freeze:
                        st["v"].mul_(self.precond_alpha).addcmul_(d_p, d_p, value=1 - self.precond_alpha)
                    g = 1.0 / (self.precond_lambda + st["v"].sqrt())
                    p.data.add_(-lr * g * d_p + torch.sqrt(2.0 * lr * g) * torch.randn_like(p.data))
                    continue
                # Gradient descent + Langevin diffusion
                p.data.add_(-lr * d_p + noise_std * torch.randn_like(p.data))

        self._t += 1
        return loss
