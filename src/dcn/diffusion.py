"""Pixel-space conditional diffusion with DCN feed-forward layers."""

import math

import torch
from torch import nn

from .transformer import TransformerBlock


def _unpatchify(patches, patch):
    b, _, size = patches.shape
    grid = 32 // patch
    return (
        patches.reshape(b, grid, grid, patch, patch, size // (patch * patch))
        .permute(0, 5, 1, 3, 2, 4)
        .reshape(b, -1, 32, 32)
    )


class PatchNoisePrior(nn.Module):
    """Fixed local Gaussian reference for predicting the residual in noise space."""

    def __init__(self, patch, channels, steps):
        super().__init__()
        if patch != 4 or channels not in (1, 3) or steps < 1:
            raise ValueError("Patch preconditioning needs 4x4 grayscale or RGB patches and positive steps")
        self.patch = patch
        # Within a patch the vector order is row, column, channel. Use one
        # analytic covariance across datasets, with no fitted statistics.
        axis = torch.arange(patch, dtype=torch.float64)
        spatial = 0.9 ** (axis[:, None] - axis).abs()
        color = 0.8 + 0.2 * torch.eye(channels, dtype=torch.float64)
        covariance = 0.25 * torch.kron(torch.kron(spatial, spatial), color)
        var, basis = torch.linalg.eigh(covariance)
        alpha = cosine_schedule(steps)[1].double()[:, None]
        total = alpha * var + (1 - alpha)
        # In each eigenmode, whiten the observed patch, then combine the
        # conditional mean of epsilon and a scaled neural residual.
        for name, diagonal in (
            ("whiten", total.rsqrt()),
            ("skip", (1 - alpha).sqrt() / total),
            ("gain", (alpha * var / total).sqrt()),
        ):
            op = (basis * diagonal[:, None, :]) @ basis.T
            self.register_buffer(name, op.float(), persistent=False)

    def patches(self, image):
        b, c, h, w = image.shape
        p = self.patch
        return image.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 3, 5, 1).reshape(b, -1, p * p * c)

    def image(self, patches):
        return _unpatchify(patches, self.patch)

    def encode(self, noisy, timestep):
        obs = self.patches(noisy).to(self.whiten.dtype)
        return self.image(obs.bmm(self.whiten[timestep])), obs.bmm(self.skip[timestep])

    def decode(self, prediction, timestep, skip):
        return self.image(skip + prediction.to(skip.dtype).bmm(self.gain[timestep]))


class TinyDiffusionTransformer(nn.Module):
    """Class-conditional DiT. Single-input FFNs use ordinary, unconditioned patch projections."""

    def __init__(
        self,
        width=128,
        layers=4,
        heads=4,
        classes=10,
        channels=3,
        diffusion_steps=100,
        hidden=512,
        *,
        ffn_factory=None,
    ):
        super().__init__()
        patch = 4
        if layers < 1:
            raise ValueError("At least one block is required")
        if channels not in (1, 3) or classes < 1:
            raise ValueError("Expected one/three channels and positive class count")
        self.width, self.patch, self.channels, self.classes = width, patch, channels, classes
        self.prior = PatchNoisePrior(patch, channels, diffusion_steps) if ffn_factory is None else None
        self.patch_embed = nn.Conv2d(channels, width, kernel_size=patch, stride=patch)
        self.position = nn.Parameter(torch.zeros(1, (32 // patch) ** 2, width))
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.label = nn.Embedding(classes, width)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(width, heads, causal=False, hidden=hidden, ffn_factory=ffn_factory)
                for _ in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.final_condition = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.readout = nn.Linear(width, patch * patch * channels)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, noisy, timestep, labels):
        freq = torch.exp(
            -math.log(10000) * torch.arange(self.width // 2, device=noisy.device) / (self.width // 2)
        )
        phase = timestep[:, None].float() * freq[None]
        time_token = self.time(torch.cat((phase.cos(), phase.sin()), -1).to(self.time[0].weight.dtype))
        label_token = self.label(labels)
        context = time_token + label_token
        if self.prior is not None:
            noisy, skip = self.prior.encode(noisy, timestep)
        h = (
            self.patch_embed(noisy.to(self.patch_embed.weight.dtype)).flatten(2).transpose(1, 2)
            + self.position
        )
        h = torch.cat((time_token[:, None], label_token[:, None], h), dim=1)
        for block in self.blocks:
            h = block(h, context)
        h = h[:, 2:]
        shift, scale = self.final_condition(context).unsqueeze(1).chunk(2, -1)
        pixels = self.readout(self.norm(h) * (1 + scale) + shift)
        if self.prior is None:
            return _unpatchify(pixels, self.patch)
        return self.prior.decode(pixels, timestep, skip)


def cosine_schedule(steps, device="cpu"):
    t = torch.arange(steps + 1, dtype=torch.float64, device=device) / steps
    cumulative = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
    beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=0.999).float()
    return beta, torch.cumprod(1 - beta, dim=0)


def add_noise(clean, noise, timesteps, alpha_bar):
    a = alpha_bar[timesteps].reshape(-1, 1, 1, 1)
    return a.sqrt() * clean + (1 - a).sqrt() * noise


@torch.no_grad()
def sample_images(model, labels, beta, alpha_bar, generator):
    """Ancestral DDPM sampling, clipped x0, fixed variance. No guidance or EMA."""
    x = torch.randn((len(labels), model.channels, 32, 32), device=labels.device, generator=generator)
    for t in reversed(range(len(beta))):
        times = torch.full_like(labels, t)
        eps = model(x, times, labels)
        a, prev = alpha_bar[t], alpha_bar[t - 1] if t else x.new_tensor(1.0)
        clean = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
        mean = beta[t] * prev.sqrt() / (1 - a) * clean
        mean += (1 - prev) * (1 - beta[t]).sqrt() / (1 - a) * x
        if t:
            variance = beta[t] * (1 - prev) / (1 - a)
            mean += variance.sqrt() * torch.randn(x.shape, device=x.device, generator=generator)
        x = mean
    return x
