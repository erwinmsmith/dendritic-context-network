"""Two cubic spline KAN layers. Each edge has a SiLU weight and eight spline coefficients."""

import math
from importlib.util import find_spec

import torch
from torch import nn
from torch.nn import functional as F


def basis(x, t):
    """Cox-de Boor recurrence for channel-specific knots, including CPU regridding."""
    u = x.unsqueeze(-1)
    y = ((u >= t[..., :-1]) & (u < t[..., 1:])).to(x.dtype)
    for d in (1, 2, 3):
        left = (u - t[..., : -d - 1]) / (t[..., d:-1] - t[..., : -d - 1])
        right = (t[..., d + 1 :] - u) / (t[..., d + 1 :] - t[..., 1:-d])
        y = left * y[..., :-1] + right * y[..., 1:]
    return y


class KANLayer(nn.Module):
    """Five intervals and eight cubic basis functions per input channel."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.base = nn.Linear(inputs, outputs)
        self.coeff = nn.Parameter(torch.empty(outputs, inputs, 8))
        nn.init.uniform_(self.coeff, -0.02 / math.sqrt(inputs), 0.02 / math.sqrt(inputs))
        self.register_buffer("knots", (torch.arange(-3, 9).float() * 0.4 - 1).repeat(inputs, 1))
        self.capture = False
        self.sample = None

    def forward(self, x):
        if self.training and self.capture:
            self.sample = x.detach().flatten(0, -2).clone()
            self.capture = False
        if x.is_cuda and x.dtype == torch.float32 and find_spec("triton") is not None:
            from ._spline_cuda import Cubic

            b = Cubic.apply(x, self.knots)
        else:
            b = basis(x, self.knots)
        return self.base(F.silu(x)) + F.linear(b.flatten(-2), self.coeff.flatten(1))

    @torch.no_grad()
    def update_grid(self, optimizer):
        # Only training-batch activations were captured. Change of basis in
        # double precision, with projections shared by all outgoing edges.
        if not self.training or self.capture or self.sample is None:
            raise RuntimeError("Regridding requires a captured training batch")
        x = self.sample.double().cpu()
        self.sample = None
        old = self.knots.double().cpu()
        order = x.sort(dim=0).values
        quantiles = order[torch.linspace(0, len(x) - 1, 6, device="cpu").long()]
        dx = (order[-1] - order[0] + 0.02) / 5
        uniform = order[0] - 0.01 + torch.arange(6, device="cpu")[:, None] * dx
        interior = 0.98 * quantiles + 0.02 * uniform
        knots = (
            torch.cat(
                [
                    interior[:1] - torch.arange(3, 0, -1, device="cpu")[:, None] * dx,
                    interior,
                    interior[-1:] + torch.arange(1, 4, device="cpu")[:, None] * dx,
                ]
            )
            .T.contiguous()
            .float()
            .double()
        )
        if not torch.all(knots.diff() > 0):
            raise RuntimeError("Spline grid must be strictly increasing")
        src = basis(x, old).transpose(0, 1)
        dest = basis(x, knots).transpose(0, 1)
        change = torch.linalg.pinv(dest, rtol=1e-5) @ src
        coef = (change @ self.coeff.detach().double().cpu().permute(1, 2, 0)).permute(2, 0, 1)
        if not torch.isfinite(coef).all():
            raise RuntimeError("Nonfinite spline coefficients after regridding")
        self.coeff.copy_(coef)
        self.knots.copy_(knots)
        optimizer.state.pop(self.coeff, None)


def spline_ffn(width, hidden):
    return nn.Sequential(KANLayer(width, hidden), KANLayer(hidden, width))
