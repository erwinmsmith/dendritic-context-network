"""Sequence comparison cells and the shared single-input SwiGLU operation."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ActiveDendrites(nn.Module):
    """Dense segment-gating control. Each neuron retains its signed winning segment."""

    def __init__(self, inputs, context, width):
        super().__init__()
        self.drive = nn.Linear(inputs, width)
        self.segments = nn.Linear(context, width * 4, bias=False)

    def forward(self, x, context):
        segments = self.segments(context).unflatten(-1, (-1, 4))
        winner = segments.abs().argmax(-1, keepdim=True)
        gate = segments.gather(-1, winner).squeeze(-1).sigmoid()
        return F.relu(self.drive(x) * gate)


class FiLM(nn.Module):
    def __init__(self, inputs, context, width):
        super().__init__()
        self.drive = nn.Linear(inputs, width)
        self.modulate = nn.Linear(context, 2 * width)

    def forward(self, x, context):
        gain, shift = self.modulate(context).chunk(2, dim=-1)
        return torch.tanh((1 + gain) * self.drive(x) + shift)


class SwiGLU(nn.Module):
    """Gate and value are bias-free projections of the same input tensor."""

    def __init__(self, inputs, width, output_size=None):
        super().__init__()
        self.branches = nn.Linear(inputs, 2 * width, bias=False)
        self.output = nn.Linear(width, width if output_size is None else output_size, bias=False)

    def forward(self, x):
        gate, drive = self.branches(x).chunk(2, dim=-1)
        return self.output(F.silu(gate) * drive)


class SplineKAN(nn.Module):
    """Fixed grid for the cognitive tasks. Transformer runs use standard_kan.spline_ffn."""

    def __init__(self, inputs, width):
        super().__init__()
        self.base = nn.Linear(inputs, width, bias=False)
        self.spline = nn.Linear(inputs * 8, width, bias=False)
        nn.init.uniform_(self.spline.weight, -0.02 / math.sqrt(inputs), 0.02 / math.sqrt(inputs))
        self.register_buffer("knots", torch.arange(-3, 9, dtype=torch.float32) * 0.4 - 1)

    def forward(self, x):
        u = x.unsqueeze(-1)
        knots = self.knots
        basis = ((u >= knots[:-1]) & (u < knots[1:])).to(x.dtype)
        for d in (1, 2, 3):
            left = (u - knots[: -d - 1]) * basis[..., :-1]
            right = (knots[d + 1 :] - u) * basis[..., 1:]
            basis = (left + right) / (0.4 * d)
        return self.base(F.silu(x)) + self.spline(basis.flatten(-2))


class GroupRationalKAN(nn.Module):
    """Eight channel groups (or fewer), each with a trainable safe (5,4) rational."""

    def __init__(self, inputs, width):
        super().__init__()
        groups = min(inputs, 8)
        self.register_buffer("index", torch.arange(inputs) * groups // inputs)
        # Near-tanh Pade initialization with a nonzero denominator gradient.
        self.numerator = nn.Parameter(torch.tensor([0.0, 1.0, 0.0, 1 / 9, 0.0, 1 / 945]).repeat(groups, 1))
        self.denominator = nn.Parameter(torch.tensor([0.0, 4 / 9, 0.0, 1 / 63]).repeat(groups, 1))
        self.mix = nn.Linear(inputs, width)

    def forward(self, x):
        a = self.numerator[self.index].unbind(-1)
        b = self.denominator[self.index].unbind(-1)
        num = a[-1]
        for coeff in reversed(a[:-1]):
            num = coeff + x * num
        den = b[-1]
        for coeff in reversed(b[:-1]):
            den = coeff + x * den
        return self.mix(num / (1 + (x * den).abs()))


class SRU(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.transform = nn.Linear(inputs, 3 * width)
        self.skip = nn.Identity() if inputs == width else nn.Linear(inputs, width, bias=False)
        self.feedback = nn.Parameter(torch.zeros(2, width))

    def forward(self, x, previous):
        drive, forget, reset = self.transform(x).chunk(3, dim=-1)
        skip = self.skip(x)
        if previous is None:
            previous = torch.zeros_like(drive[0])
        outputs = []
        for new, f, r, direct in zip(drive, forget, reset, skip):
            f = torch.sigmoid(f + self.feedback[0] * previous)
            r = torch.sigmoid(r + self.feedback[1] * previous)
            previous = torch.lerp(new, previous, f)
            outputs.append(torch.lerp(direct, previous.tanh(), r))
        return torch.stack(outputs), previous


CELLS = {
    "active-dendrites": ActiveDendrites,
    "film": FiLM,
    "swiglu": SwiGLU,
    "spline-kan": SplineKAN,
    "gr-kan": GroupRationalKAN,
    "sru": SRU,
}
CONDITIONED = {"active-dendrites", "film"}


class NeuronSequence(nn.Module):
    """Cognitive tasks supply a visible rule cue as part of the initial observation."""

    def __init__(self, inputs, context, hidden, outputs, kind):
        super().__init__()
        self.kind = kind
        self.blocks = nn.ModuleList()
        if kind not in CONDITIONED:
            inputs += context
        for width in hidden:
            dims = (inputs, context, width) if kind in CONDITIONED else (inputs, width)
            self.blocks.append(CELLS[kind](*dims))
            inputs = width
        self.readout = nn.Linear(inputs, outputs)

    def forward(self, x, context, state=None):
        h = x if self.kind in CONDITIONED else torch.cat((x, context), dim=-1)
        states = []
        for i, block in enumerate(self.blocks):
            if self.kind in CONDITIONED:
                h = block(h, context)
            elif self.kind == "sru":
                h, last = block(h, None if state is None else state[i])
                states.append(last)
            else:
                h = block(h)
        return self.readout(h), states
