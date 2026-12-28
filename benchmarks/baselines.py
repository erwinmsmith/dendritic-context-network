import torch
from torch import nn


class SequenceBaseline(nn.Module):
    """All baselines receive exactly the same sensory and rule inputs as DCN."""

    def __init__(self, input_size, context_size, hidden_sizes, output_size, kind="gru"):
        super().__init__()
        self.kind = kind
        self.blocks = nn.ModuleList()
        size = input_size + context_size
        for width in hidden_sizes:
            self.blocks.append(nn.Linear(size, width) if kind == "mlp" else nn.GRU(size, width))
            size = width
        self.gate = nn.Linear(context_size, size) if kind == "gated-gru" else None
        self.readout = nn.Linear(size, output_size)

    def forward(self, x, context, state=None):
        h = torch.cat((x, context), dim=-1)
        states = []
        for i, block in enumerate(self.blocks):
            if self.kind == "mlp":
                h = torch.tanh(block(h))
            else:
                h, final = block(h, None if state is None else state[i])
                states.append(final)
        if self.gate is not None:
            h = h * (1 + torch.tanh(self.gate(context)))
        return self.readout(h), states
