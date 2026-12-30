"""DCN feed-forward layers for causal text and class-conditional image blocks."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import DCNSequence


def _prefix_sum(state, decay):
    stride = 1
    while stride < state.size(1):
        state = torch.cat((state[:, :stride], state[:, stride:] + decay * state[:, :-stride]), dim=1)
        decay = decay * decay
        stride *= 2
    return state


class _LeakyScan(torch.autograd.Function):
    """Exact first-order adjoint. Do not save every prefix stage for backward."""

    @staticmethod
    def forward(ctx, candidate, rate):
        state = _prefix_sum(rate * candidate, 1 - rate)
        ctx.save_for_backward(candidate, rate, state)
        return state

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        candidate, rate, state = ctx.saved_tensors
        adjoint = _prefix_sum(grad_output.flip(1), 1 - rate).flip(1)
        previous = torch.cat((torch.zeros_like(state[:, :1]), state[:, :-1]), dim=1)
        grad_rate = (adjoint * (candidate - previous)).sum(dim=(0, 1))
        return rate * adjoint, grad_rate


def parallel_leaky_scan(candidate, rate):
    """Zero-state original recurrence along T, with a memory-efficient adjoint."""
    return _LeakyScan.apply(candidate, rate)


class DCNFeedForward(nn.Module):
    """One layer of two-compartment neurons with a linear soma and fast gain."""

    def __init__(self, width, hidden):
        super().__init__()
        self.network = DCNSequence(width, width, [hidden], width, lambda_s=0.9, lambda_d=0.2)
        nn.init.zeros_(self.layer.alpha)

    @property
    def layer(self):
        return self.network.layers[0]

    def forward(self, x, c):
        """Direct two-stream input, both tensors shaped [batch, tokens, width]."""
        return self.from_projections(self.layer.soma(x), self.layer.dendrite(c))

    def from_projections(self, u, dendrite_input):
        """The adapters fuse input mixing into the two existing projections."""
        layer = self.layer
        v = F.silu(dendrite_input)
        rates = torch.cat((layer.lambda_s, layer.lambda_d))
        states = parallel_leaky_scan(torch.cat((u, v), dim=-1), rates)
        soma, dendrite = states.chunk(2, dim=-1)
        z = layer.alpha * soma + layer.beta * dendrite + layer.bias + layer.gamma * soma * v
        return self.network.readout(z)


class Attention(nn.Module):
    def __init__(self, width, heads, causal):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads, self.causal = heads, causal
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        b, n, width = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        attention = self.proj(h.transpose(1, 2).reshape(b, n, width))
        return attention


def directional_views(x, c):
    """The first two tokens always use attention. Patch borders are replicated."""
    patch = x[:, 2:]
    side = math.isqrt(patch.size(1))
    if side * side != patch.size(1) or not side:
        raise ValueError("Directions require a square patch grid")
    grid = patch.unflatten(1, (side, side))
    padded = F.pad(grid.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate").permute(0, 2, 3, 1)
    views = [c]
    for y, z in ((0, 1), (2, 1), (1, 0), (1, 2)):
        neighbor = padded[:, y : y + side, z : z + side].flatten(1, 2)
        views.append(torch.cat((c[:, :2], neighbor), 1))
    return views


def directional_groups(t):
    """Split projection rows in attention/up/down/left/right order."""
    attention, local = t.chunk(2)
    return [attention, *local.tensor_split(4)]


def directional_projections(x, c, first, second, bias1, bias2):
    """Each row receives just one context view, with no new dense map."""
    left, right = [], []
    rows = map(directional_groups, (first, second, bias1, bias2))
    for ctx, a, b, u, v in zip(directional_views(x, c), *rows):
        inputs = torch.cat((x, ctx), -1)
        l, r = F.linear(inputs, torch.cat((a, b)), torch.cat((u, v))).chunk(2, dim=-1)
        left.append(l)
        right.append(r)
    return torch.cat(left, -1), torch.cat(right, -1)


def channel_signs(hidden, width):
    """Walsh patterns and their negatives, balanced separately for each channel."""
    if width < 1 or width & (width - 1) or hidden % (2 * width):
        raise ValueError("Sign routing needs power-of-two width and complete pairs of sign banks")
    bank = torch.ones(1, 1)
    while bank.size(0) < width:
        top = torch.cat((bank, bank), dim=1)
        bottom = torch.cat((bank, -bank), dim=1)
        bank = torch.cat((top, bottom), dim=0)
    positive = bank.repeat(hidden // (2 * width), 1)
    return torch.cat((positive, -positive), dim=0)


def paired_input_weights(theta, signs, soma, dendrite):
    """Compose row-specific input rotations with the existing projections.

    Output columns are [X0, X1, C0, C1]. This avoids a batch × token ×
    neuron × channel activation. No row of another neuron is used.
    """
    a, b = soma.chunk(2, dim=1)
    e, f = dendrite.chunk(2, dim=1)
    u, w = theta.cos().chunk(2)
    v, z = (signs * t for t in theta.sin().chunk(2))
    # Rotate X0 with C1 and X1 with C0 in opposite directions.
    return (torch.cat((a * u, b * w, -b * z, a * v), 1), torch.cat((-f * v, e * z, e * w, f * u), 1))


def grouped_projection(base, extra, mix, projection, *, scale=None, shift=None, eps=1e-5):
    """Apply rows g of W to scale * LN(base + mix[g] * extra) + shift.

    Center once per position and use linearity before applying the group-specific
    inverse standard deviation. Avoid storing [batch, tokens, groups, width].
    """
    x = base - base.mean(-1, keepdim=True)
    y = extra - extra.mean(-1, keepdim=True)
    xx = x.square().mean(-1, keepdim=True)
    xy = (x * y).mean(-1, keepdim=True)
    yy = y.square().mean(-1, keepdim=True)
    variance = xx + mix * (2 * xy + mix * yy)
    inv = torch.rsqrt(variance.clamp_min(0) + eps)
    if scale is not None:
        x, y = x * scale, y * scale
    w = projection.weight
    groups = (mix.numel(), -1)
    px = F.linear(x, w).unflatten(-1, groups)
    py = F.linear(y, w).unflatten(-1, groups)
    out = ((px + mix[:, None] * py) * inv.unsqueeze(-1)).flatten(-2)
    bias = projection.bias if shift is None else F.linear(shift, w, projection.bias)
    return out + bias


class TransformerBlock(nn.Module):
    """DCN by default. An optional FFN factory builds a single-input baseline per block."""

    def __init__(self, width=128, heads=4, *, causal, hidden=512, ffn_factory=None):
        super().__init__()
        if min(width, heads, hidden) < 1:
            raise ValueError("width, heads and hidden must be positive")
        self.norm1 = nn.LayerNorm(width, elementwise_affine=causal)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=causal)
        self.attn = Attention(width, heads, causal)
        self.single_input = ffn_factory is not None
        if self.single_input:
            self.ffn = ffn_factory(width, hidden)
        elif causal:
            if hidden % 64:
                raise ValueError("Text DCN width must be divisible by 64")
            self.eta = nn.Parameter(torch.ones(64))
            self.mu = nn.Parameter(torch.zeros(64))
        else:
            if width % 2 or hidden % 8:
                raise ValueError("Use even image widths and a DCN width divisible by 8")
            self.theta = nn.Parameter(torch.full((width,), math.pi / 4))
            self.register_buffer("input_signs", channel_signs(hidden, width // 2), persistent=False)
        if not self.single_input:
            self.ffn = DCNFeedForward(width, hidden)
        self.condition = None
        if not causal:
            self.condition = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
            nn.init.zeros_(self.condition[-1].weight)
            nn.init.zeros_(self.condition[-1].bias)

    def text_ffn(self, h, attention):
        layer = self.ffn.layer
        # Equivalent to applying norm2 to h + eta[g] * attention per group.
        s = grouped_projection(
            h + attention,
            attention,
            self.eta - 1,
            layer.soma,
            scale=self.norm2.weight,
            shift=self.norm2.bias,
            eps=self.norm2.eps,
        )
        slow, fast = self.mu.view(-1, 2).unbind(1)
        rate = layer.lambda_d.view(slow.numel(), -1)
        mix = torch.lerp(slow[:, None], fast[:, None], rate).flatten()
        d = grouped_projection(attention, h, mix, layer.dendrite)
        return self.ffn.from_projections(s, d)

    def image_ffn(self, x, attention):
        c = F.layer_norm(attention, (x.size(-1),))
        layer = self.ffn.layer
        s, d = paired_input_weights(self.theta, self.input_signs, layer.soma.weight, layer.dendrite.weight)
        inputs = directional_projections(x, c, s, d, layer.soma.bias, layer.dendrite.bias)
        return self.ffn.from_projections(*inputs)

    def text_residual(self, h, attention):
        residual = h + attention
        if self.single_input:
            return residual + self.ffn(self.norm2(residual))
        return residual + self.text_ffn(h, attention)

    def forward(self, h, context=None):
        if self.condition is None:
            if context is not None:
                raise ValueError("Causal blocks derive context from their own attention")
            attention = self.attn(self.norm1(h))
            return self.text_residual(h, attention)
        if context is None:
            raise ValueError("Image blocks need a combined time and class embedding")
        shift1, scale1, gate1, shift2, scale2, gate2 = self.condition(context).unsqueeze(1).chunk(6, -1)
        attention = self.attn(self.norm1(h) * (1 + scale1) + shift1)
        h = h + gate1 * attention
        x = self.norm2(h) * (1 + scale2) + shift2
        update = self.ffn(x) if self.single_input else self.image_ffn(x, attention)
        return h + gate2 * update


class TinyLanguageModel(nn.Module):
    """Decoder-only language model. Input [B,T], output [B,T,vocab_size]."""

    def __init__(
        self,
        vocab_size,
        width=128,
        layers=4,
        heads=4,
        length=256,
        hidden=512,
        embedding_dropout=0.2,
        *,
        ffn_factory=None,
    ):
        super().__init__()
        if min(vocab_size, layers, length) < 1:
            raise ValueError("vocab_size, layers and length must be positive")
        self.length = length
        if not 0 <= embedding_dropout < 1:
            raise ValueError("Embedding dropout probability must be in [0, 1)")
        self.embedding_dropout = embedding_dropout
        self.embedding = nn.Embedding(vocab_size, width)
        self.position = nn.Parameter(torch.zeros(1, length, width))
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(width, heads, causal=True, hidden=hidden, ffn_factory=ffn_factory)
                for _ in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, vocab_size, bias=False)
        self.apply(self._initialize)
        self.readout.weight = self.embedding.weight

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens):
        if tokens.size(1) > self.length:
            raise ValueError("Sequence exceeds configured context length")
        x = self.embedding(tokens)
        if self.training and self.embedding_dropout:
            x = F.dropout(x, p=self.embedding_dropout)
        h = x + self.position[:, : tokens.size(1)]
        for block in self.blocks:
            h = block(h)
        return self.readout(self.norm(h))
