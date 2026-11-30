"""Flow matching building blocks: probability paths, couplings, EMA, and ODE sampling.

Convention (same as Lipman et al. 2023 and TorchCFM): t = 0 is noise, t = 1 is data.
    x0 ~ N(0, I)              (source / noise)
    x1 ~ p_data               (target / Mario frame)
    x_t = alpha(t) * x1 + sigma(t) * x0
    u_t = alpha'(t) * x1 + sigma'(t) * x0        <- the regression target
The model learns v_theta(x_t, t) ~= u_t by minimising ||v_theta(x_t, t) - u_t||^2
(the conditional flow matching loss). Sampling integrates dx/dt = v_theta(x, t)
from t = 0 to t = 1.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn

# --------------------------------------------------------------------------------------
# Probability paths  (experiment axis: --path)
# --------------------------------------------------------------------------------------


class ProbPath:
    """Gaussian probability path x_t = alpha(t) x1 + sigma(t) x0."""

    name = "base"
    t_max = 1.0  # some paths are singular at t = 1, so training t is clipped

    def alpha(self, t):  # coefficient on data
        raise NotImplementedError

    def sigma(self, t):  # coefficient on noise
        raise NotImplementedError

    def d_alpha(self, t):
        raise NotImplementedError

    def d_sigma(self, t):
        raise NotImplementedError

    @staticmethod
    def _b(t, x):  # broadcast (B,) -> (B,1,1,1)
        return t.view(-1, *([1] * (x.ndim - 1)))

    def sample_xt_ut(self, x0, x1, t):
        a, s = self._b(self.alpha(t), x1), self._b(self.sigma(t), x1)
        da, ds = self._b(self.d_alpha(t), x1), self._b(self.d_sigma(t), x1)
        return a * x1 + s * x0, da * x1 + ds * x0


class LinearPath(ProbPath):
    """Straight line between noise and data: rectified flow (Liu et al. 2023) /
    CondOT path of Lipman et al. 2023.  alpha = t, sigma = 1 - (1 - sigma_min) t."""

    name = "linear"

    def __init__(self, sigma_min: float = 0.0):
        self.sigma_min = sigma_min

    def alpha(self, t):
        return t

    def sigma(self, t):
        return 1 - (1 - self.sigma_min) * t

    def d_alpha(self, t):
        return torch.ones_like(t)

    def d_sigma(self, t):
        return torch.full_like(t, -(1 - self.sigma_min))


class CosinePath(ProbPath):
    """Trigonometric / 'variance preserving cosine' path: alpha = sin(pi t / 2),
    sigma = cos(pi t / 2), so alpha^2 + sigma^2 = 1 (cf. Albergo & Vanden-Eijnden 2023;
    Nichol & Dhariwal 2021 cosine schedule)."""

    name = "cosine"

    def alpha(self, t):
        return torch.sin(0.5 * math.pi * t)

    def sigma(self, t):
        return torch.cos(0.5 * math.pi * t)

    def d_alpha(self, t):
        return 0.5 * math.pi * torch.cos(0.5 * math.pi * t)

    def d_sigma(self, t):
        return -0.5 * math.pi * torch.sin(0.5 * math.pi * t)


class VPPath(ProbPath):
    """Variance-preserving diffusion path from Lipman et al. 2023 (Sec. 4.1, 'VP'),
    i.e. the DDPM / score-SDE noise schedule written as a flow:
        alpha(t) = exp(-T(1 - t) / 2),  T(s) = beta_min s + (beta_max - beta_min) s^2 / 2
        sigma(t) = sqrt(1 - alpha(t)^2)
    """

    name = "vp"
    t_max = 1.0 - 1e-3  # sigma'(t) blows up at t = 1

    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0):
        self.b0, self.b1 = beta_min, beta_max

    def _T(self, s):
        return self.b0 * s + 0.5 * (self.b1 - self.b0) * s ** 2

    def _dT(self, s):
        return self.b0 + (self.b1 - self.b0) * s

    def alpha(self, t):
        return torch.exp(-0.5 * self._T(1 - t))

    def sigma(self, t):
        return torch.sqrt((1 - self.alpha(t) ** 2).clamp_min(1e-12))

    def d_alpha(self, t):
        return self.alpha(t) * 0.5 * self._dT(1 - t)

    def d_sigma(self, t):
        return -self.alpha(t) * self.d_alpha(t) / self.sigma(t)


PATHS = {"linear": LinearPath, "cosine": CosinePath, "vp": VPPath}


def build_path(name: str, sigma_min: float = 0.0) -> ProbPath:
    if name == "linear":
        return LinearPath(sigma_min)
    return PATHS[name]()


# --------------------------------------------------------------------------------------
# Couplings  (experiment axis: --coupling)
# --------------------------------------------------------------------------------------


def couple(x0: torch.Tensor, x1: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair noise samples x0 with data samples x1.

    independent ("uniform"): keep the random pairing, i.e. (x0, x1) ~ q(x0) q(x1).
    ot: minibatch optimal transport (Tong et al. 2024; Pooladian et al. 2023). Solve the
        exact OT problem between the two minibatches under squared Euclidean cost. With
        equal batch sizes and uniform weights the optimal plan is a permutation, so the
        Hungarian algorithm gives it exactly. Pairing each image with "nearby" noise makes
        the learned paths straighter, which usually means fewer ODE steps are needed.
    """
    if kind in ("independent", "uniform"):
        return x0, x1
    if kind == "ot":
        from scipy.optimize import linear_sum_assignment

        a = x0.reshape(x0.shape[0], -1).float()
        b = x1.reshape(x1.shape[0], -1).float()
        cost = torch.cdist(a, b) ** 2
        row, col = linear_sum_assignment(cost.detach().cpu().numpy())
        return x0[torch.as_tensor(row, device=x0.device)], x1[torch.as_tensor(col, device=x1.device)]
    raise ValueError(f"unknown coupling {kind}")


# --------------------------------------------------------------------------------------
# EMA  (experiment axis: --ema_decay)
# --------------------------------------------------------------------------------------


class EMA:
    """Exponential moving average of model weights: theta_ema <- d * theta_ema + (1 - d) * theta.

    decay = 0 turns EMA off (the EMA copy simply equals the live model).
    With warmup, the effective decay is min(decay, (1 + step) / (10 + step)), so early in
    training the average is not dominated by the random initialisation. This matters for
    short runs: with decay 0.9999 the average spans ~10k steps.
    See Karras et al. 2024 (EDM2) for a careful study of EMA length.
    """

    def __init__(self, model: nn.Module, decay: float, warmup: bool = True):
        self.decay = decay
        self.warmup = warmup
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.step = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.step += 1
        d = self.decay
        if self.warmup:
            d = min(d, (1 + self.step) / (10 + self.step))
        for pe, pm in zip(self.model.parameters(), model.parameters()):
            pe.lerp_(pm.detach(), 1 - d)
        for be, bm in zip(self.model.buffers(), model.buffers()):
            be.copy_(bm)

    def state_dict(self):
        return {"decay": self.decay, "step": self.step, "model": self.model.state_dict()}

    def load_state_dict(self, sd):
        self.step = sd["step"]
        self.model.load_state_dict(sd["model"])


# --------------------------------------------------------------------------------------
# Loss and sampling
# --------------------------------------------------------------------------------------


def cfm_loss(model, x1, path: ProbPath, coupling: str, generator: torch.Generator | None = None):
    """Conditional flow matching loss for one minibatch of data x1."""
    x0 = torch.randn(x1.shape, device=x1.device, generator=generator)
    x0, x1 = couple(x0, x1, coupling)
    t = torch.rand(x1.shape[0], device=x1.device, generator=generator) * path.t_max
    xt, ut = path.sample_xt_ut(x0, x1, t)
    vt = model(xt, t)
    return ((vt.float() - ut) ** 2).mean()


@torch.no_grad()
def sample(model, n: int, shape: tuple, path: ProbPath, steps: int = 50, method: str = "midpoint",
           device="cpu", seed: int | None = None, batch_size: int = 256) -> torch.Tensor:
    """Integrate dx/dt = v(x, t) from noise (t=0) to data (t=path.t_max). Returns images in [-1, 1]."""
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(seed)
    outs = []
    for start in range(0, n, batch_size):
        b = min(batch_size, n - start)
        x = torch.randn((b, *shape), generator=g).to(device)
        ts = torch.linspace(0, path.t_max, steps + 1, device=device)
        for i in range(steps):
            t, dt = ts[i], ts[i + 1] - ts[i]
            tb = t.expand(b)
            if method == "euler":
                x = x + dt * model(x, tb)
            elif method == "midpoint":
                x_mid = x + 0.5 * dt * model(x, tb)
                x = x + dt * model(x_mid, tb + 0.5 * dt)
            else:
                raise ValueError(method)
        outs.append(x.clamp(-1, 1).cpu())
    return torch.cat(outs)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """[-1, 1] (B,C,H,W) -> uint8 (B,H,W,C)."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
