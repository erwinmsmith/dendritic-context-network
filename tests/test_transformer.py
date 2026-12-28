import pytest
import torch
from torch import nn
from torch.nn import functional as F

from dcn import DCNFeedForward, TinyDiffusionTransformer, TinyLanguageModel, TransformerBlock
from dcn.diffusion import PatchNoisePrior
from dcn.transformer import directional_views, grouped_projection, paired_input_weights


def test_fast_gain_and_scan_gradients_match_explicit_recurrence():
    torch.manual_seed(2)
    net = DCNFeedForward(4, 8).double()
    layer = net.layer
    with torch.no_grad():
        layer.alpha.fill_(0.3)
        layer.beta.fill_(0.2)
    x, c = [torch.randn(2, 7, 4, dtype=torch.double, requires_grad=True) for _ in range(2)]
    actual = net(x, c)
    s = d = torch.zeros(2, 8, dtype=torch.double)
    outputs = []
    for xt, ct in zip(x.unbind(1), c.unbind(1)):
        u, v = layer.soma(xt), F.silu(layer.dendrite(ct))
        s = (1 - layer.lambda_s) * s + layer.lambda_s * u
        d = (1 - layer.lambda_d) * d + layer.lambda_d * v
        h = layer.alpha * s + layer.beta * d + layer.bias + layer.gamma * s * v
        outputs.append(net.network.readout(h))
    expected = torch.stack(outputs, 1)
    torch.testing.assert_close(actual, expected)
    inputs = (x, c, *net.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs)
    )


def test_grouped_projection_is_normalized_per_group():
    torch.manual_seed(3)
    x, a = torch.randn(2, 2, 5, 6, dtype=torch.double)
    mix = torch.tensor([-0.4, 0.2, 1.0, 1.2], dtype=torch.double)
    proj = nn.Linear(6, 8).double()
    scale, shift = torch.randn(2, 6, dtype=torch.double)
    expected = torch.cat(
        [
            proj(F.layer_norm(x + m * a, (6,), scale, shift))[..., 2 * i : 2 * i + 2]
            for i, m in enumerate(mix)
        ],
        -1,
    )
    torch.testing.assert_close(grouped_projection(x, a, mix, proj, scale=scale, shift=shift), expected)


def test_rate_mixing_uses_each_neurons_own_dendrite_rate():
    block = TransformerBlock(width=8, heads=2, causal=True, hidden=64).double()
    layer = block.ffn.layer
    with torch.no_grad():
        block.mu.copy_(torch.randn_like(block.mu))
        block.eta.copy_(torch.randn_like(block.eta))
        layer.logit_lambda_d.copy_(torch.linspace(-2, 2, 64))
    h, a = torch.randn(2, 1, 5, 8, dtype=torch.double)
    slow, fast = block.mu.view(-1, 2).repeat_interleave(2, dim=0).unbind(1)
    mix = slow * (1 - layer.lambda_d) + fast * layer.lambda_d
    x = block.norm2(h[..., None, :] + block.eta[:, None] * a[..., None, :])
    c = F.layer_norm(a[..., None, :] + mix[:, None] * h[..., None, :], (8,))
    u = (x * layer.soma.weight).sum(-1) + layer.soma.bias
    v = (c * layer.dendrite.weight).sum(-1) + layer.dendrite.bias
    torch.testing.assert_close(block.text_ffn(h, a), block.ffn.from_projections(u, v))


def test_text_is_causal_and_embeddings_are_tied():
    model = TinyLanguageModel(23, width=16, heads=2, hidden=64, layers=2, length=10).eval()
    assert model.embedding.weight is model.readout.weight
    tokens = torch.randint(0, 23, (3, 10))
    changed = tokens.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 23
    torch.testing.assert_close(model(tokens)[:, :5], model(changed)[:, :5])
    with pytest.raises(ValueError):
        model(torch.zeros(1, 11, dtype=torch.long))


def test_neighbor_directions_and_condition_tokens():
    x = torch.tensor([[[-1.0], [-1.0], [1.0], [2.0], [3.0], [4.0]]])
    c = x + 10
    a, north, south, west, east = directional_views(x, c)
    torch.testing.assert_close(a, c)
    for view in (north, south, west, east):
        torch.testing.assert_close(view[:, :2], c[:, :2])
    assert north.flatten()[2:].tolist() == [1, 2, 1, 2]
    assert south.flatten()[2:].tolist() == [3, 4, 3, 4]
    assert west.flatten()[2:].tolist() == [1, 1, 3, 3]
    assert east.flatten()[2:].tolist() == [2, 2, 4, 4]


def test_image_pairs_match_crossed_rotation():
    block = TransformerBlock(width=8, heads=2, hidden=16, causal=False)
    layer = block.ffn.layer
    angles = torch.randn_like(block.theta)
    signs = block.input_signs
    w_s, w_d = paired_input_weights(angles, signs, layer.soma.weight, layer.dendrite.weight)
    x0, x1, c0, c1 = torch.randn(4, 4)
    p, q = angles.chunk(2)
    soma = torch.cat((p.cos() * x0 + signs * p.sin() * c1, q.cos() * x1 - signs * q.sin() * c0), -1)
    dend = torch.cat((q.cos() * c0 + signs * q.sin() * x1, p.cos() * c1 - signs * p.sin() * x0), -1)
    inputs = torch.cat((x0, x1, c0, c1))
    torch.testing.assert_close(w_s @ inputs, (soma * layer.soma.weight).sum(-1))
    torch.testing.assert_close(w_d @ inputs, (dend * layer.dendrite.weight).sum(-1))


@pytest.mark.parametrize("channels", [1, 3])
def test_dit_patch_order_and_initial_skip(channels):
    prior = PatchNoisePrior(4, channels, 8)
    model = TinyDiffusionTransformer(
        width=16, layers=1, heads=2, channels=channels, hidden=64, diffusion_steps=8
    )
    noisy = torch.randn(2, channels, 32, 32)
    time = torch.tensor([0, 7])
    torch.testing.assert_close(prior.image(prior.patches(noisy)), noisy)
    _, skip = prior.encode(noisy, time)
    actual = model(noisy, time, torch.tensor([1, 3]))
    torch.testing.assert_close(actual, prior.image(skip))
    actual.square().mean().backward()
    assert model.readout.weight.grad.abs().sum() > 0
