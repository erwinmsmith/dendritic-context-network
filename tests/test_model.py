import pytest
import torch
from torch.func import functional_call

from dcn import DCN, DCNLayer, DCNSequence, detach_state


def test_static_chain_rule():
    torch.manual_seed(0)
    layer = DCNLayer(3, 2, 4).double()
    x = torch.randn(2, 3, dtype=torch.double, requires_grad=True)
    c = torch.randn(2, 2, dtype=torch.double, requires_grad=True)
    s, d = torch.tanh(layer.soma(x)), torch.tanh(layer.dendrite(c))
    h = layer(x, c)
    delta = 1 - h.square()
    expected_x = (delta * (layer.alpha + layer.gamma * d) * (1 - s.square())) @ layer.soma.weight
    expected_c = (delta * (layer.beta + layer.gamma * s) * (1 - d.square())) @ layer.dendrite.weight
    gx, gc = torch.autograd.grad(h.sum(), (x, c))
    torch.testing.assert_close(gx, expected_x)
    torch.testing.assert_close(gc, expected_c)


@pytest.mark.parametrize("temporal", [False, True])
def test_multilayer_parameter_gradcheck(temporal):
    torch.manual_seed(2)
    model = (DCNSequence(2, 2, [2, 2], 2) if temporal else DCN(2, 2, [2, 2], 2)).double()
    x = torch.randn((3, 1, 2) if temporal else (1, 2), dtype=torch.double, requires_grad=True)
    c = torch.randn_like(x, requires_grad=True)
    names, params = zip(*model.named_parameters())
    kwargs = {}
    if temporal:
        mask = torch.tensor([[[True, True]], [[False, True]], [[True, False]]])
        kwargs = {"dendrite_mask": mask}

    def function(x, c, *p):
        result = functional_call(model, dict(zip(names, p)), (x, c), kwargs)
        return result[0] if temporal else result

    assert torch.autograd.gradcheck(function, (x, c, *params), atol=1e-5)


def test_hold_retains_earlier_context_gradient():
    torch.manual_seed(3)
    model = DCNSequence(2, 2, [3], 1).double()
    x = torch.randn(4, 1, 2, dtype=torch.double)
    c = torch.randn_like(x, requires_grad=True)
    mask = torch.tensor([True, False, False, False]).reshape(4, 1, 1)
    logits, state = model(x, c, dendrite_mask=mask)
    first = model(x[:1], c[:1])[1][0].dendrite
    torch.testing.assert_close(first, state[0].dendrite)
    logits[-1].sum().backward()
    assert c.grad[0].abs().sum() > 0
    assert torch.count_nonzero(c.grad[1:]) == 0


def test_chunked_execution_preserves_values_and_gradients():
    torch.manual_seed(4)
    model = DCNSequence(2, 2, [3, 4], 2).double()
    x = torch.randn(6, 2, 2, dtype=torch.double)
    c = torch.randn_like(x, requires_grad=True)
    mask = torch.rand(6, 2, 2) > 0.5
    whole, _ = model(x, c, dendrite_mask=mask)
    a, state = model(x[:3], c[:3], dendrite_mask=mask[:3])
    b, _ = model(x[3:], c[3:], state, dendrite_mask=mask[3:])
    joined = torch.cat([a, b])
    torch.testing.assert_close(whole, joined)
    torch.testing.assert_close(
        torch.autograd.grad(whole.sum(), c)[0], torch.autograd.grad(joined.sum(), c)[0]
    )
    _, state = model(x[:3], c[:3])
    detached = detach_state(state)
    assert all(not v.requires_grad for item in detached for v in vars(item).values())
    for before, after in zip(state, detached):
        torch.testing.assert_close(before.soma, after.soma)


def test_reset_removes_previous_trial_history():
    model = DCNSequence(2, 1, [3], 2)
    x, c = torch.randn(5, 2, 2), torch.randn(5, 2, 1)
    reset = torch.zeros(5, 2, dtype=torch.bool)
    reset[2] = True
    whole, _ = model(x, c, reset_mask=reset)
    fresh, _ = model(x[2:], c[2:])
    torch.testing.assert_close(whole[2:], fresh)


def test_discrete_leak_closed_form_and_masked_updates():
    model = DCNSequence(1, 1, [2], 1, lambda_s=0.4, lambda_d=0.15).double()
    layer = model.layers[0]
    x, c = torch.ones(4, 1, 1, dtype=torch.double), torch.ones(4, 1, 1, dtype=torch.double)
    _, dense = model(x, c)
    torch.testing.assert_close(
        dense[0].soma, (1 - (1 - layer.lambda_s) ** 4) * torch.tanh(layer.soma(x[0]))
    )
    torch.testing.assert_close(
        dense[0].dendrite, (1 - (1 - layer.lambda_d) ** 4) * torch.tanh(layer.dendrite(c[0]))
    )
    mask = torch.tensor([False, False, False, True]).reshape(4, 1, 1)
    _, sparse = model(x, c, soma_mask=mask, dendrite_mask=mask)
    _, once = model(x[:1], c[:1])
    torch.testing.assert_close(sparse[0].soma, once[0].soma)
    torch.testing.assert_close(sparse[0].dendrite, once[0].dendrite)
    _, frozen = model(x, c, soma_mask=mask & False, dendrite_mask=mask & False)
    assert frozen[0].soma.abs().sum() == 0


def test_lambda_full_time_gradient_and_optimizer_update():
    model = DCNSequence(1, 1, [2], 1, lambda_s=0.4, lambda_d=0.15).double()
    layer = model.layers[0]
    x, c = torch.ones(4, 1, 1), torch.ones(4, 1, 1)
    with torch.no_grad():
        for projection in (layer.soma, layer.dendrite):
            projection.weight.fill_(0.4)
            projection.bias.fill_(0.1)
    x, c = x.double(), c.double()
    before = [layer.lambda_s.detach().clone(), layer.lambda_d.detach().clone()]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    _, state = model(x, c)
    (state[0].soma.sum() + state[0].dendrite.sum()).backward()
    for projection, rate, raw in (
        (layer.soma, layer.lambda_s, layer.logit_lambda_s),
        (layer.dendrite, layer.lambda_d, layer.logit_lambda_d),
    ):
        # a_T = (1-(1-lambda)^T)*candidate for constant inputs and zero initial state.
        expected = 4 * (1 - rate) ** 3 * torch.tanh(projection(x[0])).squeeze(0) * rate * (1 - rate)
        torch.testing.assert_close(raw.grad, expected)
    optimizer.step()
    assert not torch.equal(before[0], layer.lambda_s)
    assert not torch.equal(before[1], layer.lambda_d)


@pytest.mark.parametrize("rate", [0.0, 1.0, -0.1, float("nan")])
def test_invalid_lambda_initialization(rate):
    with pytest.raises(ValueError):
        DCNSequence(1, 1, [2], 1, lambda_d=rate)


def test_multilayer_matches_requested_recurrence():
    torch.manual_seed(7)
    model = DCNSequence(2, 2, [3, 2], 1).double()
    x, c = torch.randn(4, 1, 2, dtype=torch.double), torch.randn(4, 1, 2, dtype=torch.double)
    soma = [torch.zeros(1, n, dtype=torch.double) for n in (3, 2)]
    dendrite = [v.clone() for v in soma]
    expected = []
    for t in range(4):
        h = x[t]
        for i, layer in enumerate(model.layers):
            soma[i] = (1 - layer.lambda_s) * soma[i] + layer.lambda_s * torch.tanh(layer.soma(h))
            dendrite[i] = (1 - layer.lambda_d) * dendrite[i] + layer.lambda_d * torch.tanh(
                layer.dendrite(c[t])
            )
            h = torch.tanh(
                layer.alpha * soma[i]
                + layer.beta * dendrite[i]
                + layer.gamma * soma[i] * dendrite[i]
                + layer.bias
            )
        expected.append(model.readout(h))
    actual, _ = model(x, c)
    torch.testing.assert_close(actual, torch.stack(expected))


def test_small_rule_problem_can_be_learned():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = DCN(1, 1, [4], 2)
    x = torch.tensor([[-1.0], [-1.0], [1.0], [1.0]])
    c = torch.tensor([[-1.0], [1.0], [-1.0], [1.0]])
    y = (x[:, 0] * c[:, 0] > 0).long()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    for _ in range(150):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x, c), y)
        loss.backward()
        optimizer.step()
    assert torch.equal(model(x, c).argmax(-1), y)
