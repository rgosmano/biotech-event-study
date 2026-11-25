"""A learned null distribution for event-window abnormal returns.

Event-study tests compare an event's abnormal return with what the stock does on an
ordinary day. The usual tests assume that comparison distribution is Gaussian, as does the
residual ("complement") part of diffusion factor models (Chen, Xu, Xu and Zhang, 2025).
For small drug developers the residual carries most of the variance and has fat tails, so
here its distribution is learned instead.

The model is a denoising diffusion probabilistic model (Ho, Jain and Abbeel, 2020) of
4-day paths of standardised abnormal returns z = AR / sigma, conditioned on three features
of the stock's own estimation-window residuals (log volatility, skewness, log kurtosis).
Each coordinate is modelled as asinh(z), which tames the tails for training and is undone
after sampling. The noise-prediction network is a small MLP; the diffusion time enters
through sinusoidal (Fourier) features.

Sampling many paths for an event gives the null distribution of its standardised CAR,
S = sum(z) / 2, from which a p-value follows.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

DIM = 4


def time_features(t: torch.Tensor, n: int = 16) -> torch.Tensor:
    """Sinusoidal features of diffusion time t in [0, 1] (n/2 frequencies, sin and cos)."""
    freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), n // 2))
    ang = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


class NoiseNet(nn.Module):
    def __init__(self, cond_dim: int, hidden: int = 128, temb: int = 16):
        super().__init__()
        self.temb = temb
        self.net = nn.Sequential(
            nn.Linear(DIM + cond_dim + temb, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, DIM))

    def forward(self, x, t, c):
        return self.net(torch.cat([x, c, time_features(t, self.temb)], dim=1))


class DiffusionNull:
    """Conditional DDPM on asinh-transformed 4-day standardised abnormal-return paths."""

    def __init__(self, cond_dim: int = 3, steps: int = 100, hidden: int = 128, seed: int = 0):
        torch.manual_seed(seed)
        self.T = steps
        s = 0.008  # cosine schedule (Nichol and Dhariwal, 2021)
        f = torch.cos((torch.arange(steps + 1) / steps + s) / (1 + s) * math.pi / 2) ** 2
        abar = f / f[0]
        alpha = (abar[1:] / abar[:-1]).clamp(0.001, 0.9999)  # beta capped at 0.999, as is standard
        self.alpha = alpha
        self.abar = torch.cumprod(alpha, 0)
        self.net = NoiseNet(cond_dim, hidden)
        self.c_mean = self.c_std = None
        self.u_max = None  # largest |asinh(z)| seen in training; samples are clipped at 1.1x
        self.seed = seed

    # ---- training ----------------------------------------------------------------------
    def fit(self, z: np.ndarray, c: np.ndarray, iters: int = 15000, batch: int = 1024, lr: float = 1e-3):
        """z: (n, 4) standardised abnormal returns; c: (n, cond_dim) features. Returns the loss path."""
        g = torch.Generator().manual_seed(self.seed)
        x0 = torch.asinh(torch.as_tensor(z, dtype=torch.float32))
        self.u_max = float(x0.abs().max())
        cc = torch.as_tensor(c, dtype=torch.float32)
        self.c_mean, self.c_std = cc.mean(0), cc.std(0).clamp_min(1e-6)
        cc = (cc - self.c_mean) / self.c_std
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        losses = []
        for _ in range(iters):
            i = torch.randint(0, len(x0), (batch,), generator=g)
            k = torch.randint(0, self.T, (batch,), generator=g)
            eps = torch.randn(batch, DIM, generator=g)
            ab = self.abar[k][:, None]
            xt = ab.sqrt() * x0[i] + (1 - ab).sqrt() * eps
            loss = ((self.net(xt, (k + 1).float() / self.T, cc[i]) - eps) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        return np.array(losses)

    # ---- sampling ----------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, c: np.ndarray, m: int, chunk: int = 200_000) -> np.ndarray:
        """m paths for each row of c. Returns (len(c), m, 4) standardised abnormal returns."""
        g = torch.Generator().manual_seed(self.seed + 1)
        cc = (torch.as_tensor(c, dtype=torch.float32) - self.c_mean) / self.c_std
        cond = cc.repeat_interleave(m, dim=0)
        out = []
        for start in range(0, len(cond), chunk):
            cb = cond[start:start + chunk]
            x = torch.randn(len(cb), DIM, generator=g)
            for k in range(self.T - 1, -1, -1):
                t = torch.full((len(cb),), (k + 1) / self.T)
                eps = self.net(x, t, cb)
                a, ab = self.alpha[k], self.abar[k]
                mean = (x - (1 - a) / (1 - ab).sqrt() * eps) / a.sqrt()
                if k > 0:
                    var = (1 - a) * (1 - self.abar[k - 1]) / (1 - ab)  # posterior variance
                    x = mean + var.sqrt() * torch.randn(len(cb), DIM, generator=g)
                else:
                    x = mean
            out.append(torch.sinh(x.clamp(-1.1 * self.u_max, 1.1 * self.u_max)))
        return torch.cat(out).reshape(len(c), m, DIM).numpy()


def residual_features(z: np.ndarray) -> np.ndarray:
    """(log sigma is added by the caller) skewness and log kurtosis of standardised residuals."""
    z = z[np.isfinite(z)]
    m = z.mean()
    s = z.std()
    skew = np.mean(((z - m) / s) ** 3)
    kurt = np.mean(((z - m) / s) ** 4)
    return np.array([skew, np.log(kurt)])


def two_sided_p(null: np.ndarray, observed: float) -> float:
    """P(|S*| >= |S|) from null draws, with the +1 correction so it is never zero."""
    return (1 + np.sum(np.abs(null) >= abs(observed))) / (len(null) + 1)
