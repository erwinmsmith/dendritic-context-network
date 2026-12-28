"""Differentiable two-compartment units. See README.md for equations."""

import itertools
from dataclasses import dataclass
from math import log

import torch
from torch import Tensor, nn


@torch.jit.script
def _leaky_scan(candidate: Tensor, initial: Tensor, rate: Tensor) -> Tensor:
    states = torch.jit.annotate(list[Tensor], [])
    state = initial
    for t in range(candidate.size(0)):
        state = (1 - rate) * state + rate * candidate[t]
        states.append(state)
    return torch.stack(states)


@dataclass
class LayerState:
    soma: Tensor
    dendrite: Tensor


def detach_state(state: list[LayerState]) -> list[LayerState]:
    """Preserve compartment values but cut history at a TBPTT boundary."""
    return [LayerState(s.soma.detach(), s.dendrite.detach()) for s in state]


class DCNLayer(nn.Module):
    def __init__(self, input_size: int, context_size: int, hidden_size: int, interaction: bool = True):
        super().__init__()
        if min(input_size, context_size, hidden_size) <= 0:
            raise ValueError("All dimensions must be positive")
        self.soma = nn.Linear(input_size, hidden_size)
        self.dendrite = nn.Linear(context_size, hidden_size)
        self.alpha = nn.Parameter(torch.ones(hidden_size))
        self.beta = nn.Parameter(torch.zeros(hidden_size))
        self.gamma = nn.Parameter(torch.ones(hidden_size)) if interaction else None
        self.bias = nn.Parameter(torch.zeros(hidden_size))

    def integration_logit(self, s: Tensor, d: Tensor) -> Tensor:
        z = self.alpha * s + self.beta * d + self.bias
        if self.gamma is not None:
            z = z + self.gamma * s * d
        return z

    def integrate(self, s: Tensor, d: Tensor) -> Tensor:
        return torch.tanh(self.integration_logit(s, d))

    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        return self.integrate(torch.tanh(self.soma(x)), torch.tanh(self.dendrite(context)))


class DCN(nn.Module):
    """Static multilayer DCN. The same external context enters every layer."""

    def __init__(
        self,
        input_size: int,
        context_size: int,
        hidden_sizes: list[int],
        output_size: int,
        interaction: bool = True,
    ):
        super().__init__()
        if not hidden_sizes or output_size <= 0:
            raise ValueError("Use at least one hidden layer and a positive output size")
        sizes = [input_size, *hidden_sizes]
        self.layers = nn.ModuleList(
            [DCNLayer(a, context_size, b, interaction) for a, b in itertools.pairwise(sizes)]
        )
        self.readout = nn.Linear(sizes[-1], output_size)

    def features(self, x: Tensor, context: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x, context)
        return x

    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        return self.readout(self.features(x, context))


class TemporalLayer(DCNLayer):
    def __init__(
        self,
        input_size: int,
        context_size: int,
        hidden_size: int,
        lambda_s: float,
        lambda_d: float,
        interaction: bool,
    ):
        super().__init__(input_size, context_size, hidden_size, interaction)
        if not (0 < lambda_s < 1 and 0 < lambda_d < 1):
            raise ValueError("Initial mixing rates must be strictly between 0 and 1")
        self.logit_lambda_s = nn.Parameter(torch.full((hidden_size,), log(lambda_s / (1 - lambda_s))))
        self.logit_lambda_d = nn.Parameter(torch.full((hidden_size,), log(lambda_d / (1 - lambda_d))))

    @property
    def lambda_s(self) -> Tensor:
        return torch.sigmoid(self.logit_lambda_s)

    @property
    def lambda_d(self) -> Tensor:
        return torch.sigmoid(self.logit_lambda_d)

    def step(
        self, x: Tensor, context: Tensor, state: LayerState, soma_update: Tensor, dendrite_update: Tensor
    ) -> tuple[Tensor, LayerState]:
        candidate_s = torch.tanh(self.soma(x))
        candidate_d = torch.tanh(self.dendrite(context))
        s_next = (1 - self.lambda_s) * state.soma + self.lambda_s * candidate_s
        d_next = (1 - self.lambda_d) * state.dendrite + self.lambda_d * candidate_d
        # Holding a state must preserve the autograd path, not detach it.
        s = torch.where(soma_update, s_next, state.soma)
        d = torch.where(dendrite_update, d_next, state.dendrite)
        new_state = LayerState(s, d)
        return self.integrate(s, d), new_state


class DCNSequence(nn.Module):
    """Time-major [T,B,D] network with explicit state and per-layer event masks.

    At each event, layers execute bottom-up using the latest lower-layer output.
    Default dynamics are a_t = (1 - lambda_a) a_(t-1) + lambda_a candidate_t.
    Optional masks hold selected compartments; no elapsed-time compensation.
    Lambda is learned per unit, while event masks are externally specified.
    """

    def __init__(
        self,
        input_size: int,
        context_size: int,
        hidden_sizes: list[int],
        output_size: int,
        lambda_s: float = 0.5,
        lambda_d: float = 0.2,
        interaction: bool = True,
    ):
        super().__init__()
        if not hidden_sizes or output_size <= 0:
            raise ValueError("Use at least one hidden layer and a positive output size")
        self.input_size, self.context_size = input_size, context_size
        self.hidden_sizes = tuple(hidden_sizes)
        sizes = [input_size, *hidden_sizes]
        self.layers = nn.ModuleList(
            [
                TemporalLayer(a, context_size, b, lambda_s, lambda_d, interaction)
                for a, b in itertools.pairwise(sizes)
            ]
        )
        self.readout = nn.Linear(sizes[-1], output_size)

    def initial_state(self, batch_size: int, reference: Tensor) -> list[LayerState]:
        return [
            LayerState(reference.new_zeros(batch_size, n), reference.new_zeros(batch_size, n))
            for n in self.hidden_sizes
        ]

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        state: list[LayerState] | None = None,
        *,
        soma_mask: Tensor | None = None,
        dendrite_mask: Tensor | None = None,
        reset_mask: Tensor | None = None,
    ) -> tuple[Tensor, list[LayerState]]:
        if x.ndim != 3 or x.shape[-1] != self.input_size or x.shape[0] == 0:
            raise ValueError("x must have nonempty shape [T,B,input_size]")
        t_count, batch, _ = x.shape
        if context.shape != (t_count, batch, self.context_size):
            raise ValueError("context must have shape [T,B,context_size]")
        dense = soma_mask is None and dendrite_mask is None and reset_mask is None
        shape = (t_count, batch, len(self.layers))
        masks = []
        for mask in (soma_mask, dendrite_mask):
            if mask is None:
                mask = torch.ones(shape, dtype=torch.bool, device=x.device)
            if mask.shape != shape or mask.dtype != torch.bool:
                raise ValueError("Update masks must be bool [T,B,layers]")
            masks.append(mask.to(x.device))
        soma_mask, dendrite_mask = masks
        if reset_mask is not None:
            if reset_mask.shape != (t_count, batch) or reset_mask.dtype != torch.bool:
                raise ValueError("reset_mask must be bool [T,B]")
            reset_mask = reset_mask.to(x.device)
        state = self.initial_state(batch, x) if state is None else list(state)
        if len(state) != len(self.layers):
            raise ValueError("State must contain one entry per layer")
        for item, width in zip(state, self.hidden_sizes):
            if item.soma.shape != (batch, width) or item.dendrite.shape != (batch, width):
                raise ValueError("State dimensions do not match this network and batch")
        if dense:
            # Each layer's candidates are independent across time; batch its projections.
            h, next_state = x, []
            for layer, previous in zip(self.layers, state):
                s = _leaky_scan(torch.tanh(layer.soma(h)), previous.soma, layer.lambda_s)
                d = _leaky_scan(torch.tanh(layer.dendrite(context)), previous.dendrite, layer.lambda_d)
                h = layer.integrate(s, d)
                next_state.append(LayerState(s[-1], d[-1]))
            return self.readout(h), next_state
        outputs = []
        for t in range(t_count):
            h = x[t]
            next_state = []
            for i, layer in enumerate(self.layers):
                previous = state[i]
                if reset_mask is not None:
                    reset = reset_mask[t, :, None]
                    previous = LayerState(*(torch.where(reset, 0.0, v) for v in vars(previous).values()))
                h, item = layer.step(
                    h, context[t], previous, soma_mask[t, :, i, None], dendrite_mask[t, :, i, None]
                )
                next_state.append(item)
            state = next_state
            outputs.append(self.readout(h))
        return torch.stack(outputs), state
