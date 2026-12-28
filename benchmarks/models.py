"""Shared comparison models and parameter-budget matching."""

from torch import nn

from dcn import DCN, DCNSequence

from .baselines import SequenceBaseline
from .neuron_baselines import CELLS, NeuronSequence

MODEL_NAMES = ["dcn", "dcn-static", "no-interaction", "gru", "gated-gru", "mlp", *CELLS]


class StaticSequence(nn.Module):
    def __init__(self, *dimensions):
        super().__init__()
        self.network = DCN(*dimensions)

    def forward(self, x, context, state=None):
        return self.network(x, context), []


def make_model(kind, input_size, context_size, hidden, output_size, lambda_s=0.5, lambda_d=0.2):
    dimensions = (input_size, context_size, hidden, output_size)
    if kind in ("dcn", "no-interaction"):
        return DCNSequence(
            *dimensions, lambda_s=lambda_s, lambda_d=lambda_d, interaction=kind != "no-interaction"
        )
    if kind == "dcn-static":
        return StaticSequence(*dimensions)
    if kind in CELLS:
        return NeuronSequence(*dimensions, kind=kind)
    if kind not in MODEL_NAMES:
        raise ValueError(f"Unknown model {kind}")
    return SequenceBaseline(*dimensions, kind=kind)


def matched_hidden(kind, input_size, context_size, output_size, layers, budget):
    def count(width):
        model = make_model(kind, input_size, context_size, [width] * layers, output_size)
        return sum(p.numel() for p in model.parameters())

    low, high = 1, 2048
    while low < high:
        mid = (low + high) // 2
        if count(mid) < budget:
            low = mid + 1
        else:
            high = mid
    width = min({max(1, low - 1), low}, key=lambda v: abs(count(v) - budget))
    return [width] * layers


class ImagePresentation(nn.Module):
    """Reset state per image; present the complete image K times to temporal models."""

    def __init__(self, kind, tasks, hidden, presentation_steps=4):
        super().__init__()
        self.kind = kind
        self.steps = presentation_steps
        self.encoder = make_model(kind, 784, tasks, hidden, 10)

    def forward(self, x, context):
        # Repeating a stateless map changes nothing; avoid redundant identical work.
        stateless = self.kind in ("dcn-static", "mlp") or (self.kind in CELLS and self.kind != "sru")
        steps = 1 if stateless else self.steps
        logits, _ = self.encoder(
            x.unsqueeze(0).expand(steps, -1, -1), context.unsqueeze(0).expand(steps, -1, -1)
        )
        return logits[-1]
