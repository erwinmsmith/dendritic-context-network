"""Regression tests for the single-input Transformer comparisons."""

import json
import sys

import pytest
import torch
from torch.nn import functional as F

from benchmarks import train
from benchmarks.quality import reference_manifest
from benchmarks.standard_kan import KANLayer, basis
from dcn.inference import TokenCache, optimize

TEXT = {"length": 16, "vocab_size": 41}
IMAGE = {"channels": 3, "classes": 10}


@pytest.mark.parametrize("kind,hidden,params", [("swiglu", 523, 1551792), ("spline-kan", 87, 1551116)])
@pytest.mark.parametrize("image", [False, True])
def test_ffn_receives_only_the_normalized_residual(kind, hidden, params, image):
    torch.manual_seed(0)
    model = train.build_model("cifar10" if image else "story_rules", IMAGE if image else TEXT, kind)
    assert len({id(b.ffn) for b in model.blocks}) == 4
    if image:
        assert model.prior is None and sum(p.numel() for p in model.parameters()) == params
    else:
        assert model.embedding_dropout == 0 and model.readout.weight is model.embedding.weight
    block = model.blocks[0]
    assert not any(hasattr(block, key) for key in ("theta", "eta", "mu"))
    h = torch.randn(2, 5, 128)
    if image:
        context = torch.randn(2, 128)
        # Exercise nonzero adaLN shifts, scales and gates before training.
        torch.nn.init.normal_(block.condition[1].weight, std=0.02)
        s1, a1, g1, s2, a2, g2 = block.condition(context).unsqueeze(1).chunk(6, -1)
        residual = h + g1 * block.attn(block.norm1(h) * (1 + a1) + s1)
        x = block.norm2(residual) * (1 + a2) + s2
    else:
        context, g2 = None, 1
        residual = h + block.attn(block.norm1(h))
        x = block.norm2(residual)

    ffn = block.ffn
    if kind == "swiglu":
        assert ffn.branches.bias is None and ffn.output.bias is None
        assert ffn.branches.weight.shape == (2 * hidden, 128)
        w_gate, w_value = ffn.branches.weight.chunk(2)
        update = F.linear(F.silu(x @ w_gate.T) * (x @ w_value.T), ffn.output.weight)
    else:
        assert [u.coeff.shape for u in ffn] == [(hidden, 128, 8), (128, hidden, 8)]
        update = ffn[1](ffn[0](x))
    out = block(h, context)
    torch.testing.assert_close(out, residual + g2 * update)
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ffn.parameters())


@pytest.mark.parametrize("kind", ["swiglu", "spline-kan"])
@torch.inference_mode()
def test_standard_text_cache_matches_causal_forward(kind):
    model = train.build_model("story_rules", TEXT, kind).eval()
    ids = torch.randint(0, TEXT["vocab_size"], (2, 11))
    logits = model(ids)
    cache = TokenCache(model)
    torch.testing.assert_close(cache(ids[:, :8]), logits[:, 7:8])
    for i in range(8, 11):
        torch.testing.assert_close(cache(ids[:, i : i + 1]), logits[:, i : i + 1])
    assert all(state is None for _, state in cache._layers)
    with pytest.raises(ValueError, match="DCN"):
        optimize(model)


def test_regrid_uses_training_only_and_resets_only_spline_moments():
    assert [s for s in range(2401) if train.grid_update_due(s)] == list(range(200, 2001, 200))
    layer = KANLayer(3, 5)
    optimizer = torch.optim.AdamW(layer.parameters())
    x = torch.randn(4, 21, 3)
    x[..., 0] = 0  # A constant channel still needs strictly increasing knots.
    layer.capture = True
    layer.eval()(x + 100)
    assert layer.sample is None
    with pytest.raises(RuntimeError, match="training batch"):
        layer.update_grid(optimizer)
    layer.train()(x).square().mean().backward()
    optimizer.step()
    assert layer.coeff in optimizer.state
    layer.update_grid(optimizer)
    assert layer.coeff not in optimizer.state and layer.base.weight in optimizer.state
    assert layer.sample is None and layer.knots.shape == (3, 12)
    assert (layer.knots.diff() > 0).all() and torch.isfinite(layer.coeff).all()
    torch.testing.assert_close(layer.knots[0, 3:9], torch.linspace(-0.0002, 0.0002, 6))
    restored = KANLayer(3, 5)
    restored.load_state_dict(layer.state_dict())
    torch.testing.assert_close(restored.eval()(x), layer.eval()(x))
    torch.testing.assert_close(basis(x, layer.knots).sum(-1), torch.ones_like(x))


@pytest.mark.parametrize("kind", ["swiglu", "spline-kan"])
def test_training_entry_point_and_strict_reload(tmp_path, monkeypatch, kind):
    run = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "rule_bridge",
            "--model",
            kind,
            "--device",
            "cpu",
            "--batch-size",
            "1",
            "--steps",
            "1",
            "--eval-batches",
            "1",
            "--out",
            str(run),
        ],
    )
    train.main()
    checkpoint = train.read_checkpoint(run)
    config = checkpoint["config"]
    assert config["ffn_type"] == kind and config["embedding_dropout"] == 0
    assert json.loads((run / "summary.json").read_text())["ffn_hidden"] == train.FFNS[kind][0]
    model = train.restore_model(checkpoint, {"vocab_size": 23, "length": 64})
    assert not model.training and model.blocks[0].single_input


def test_image_checkpoint_formats_and_prepared_data(tmp_path):
    model = train.build_model("cifar10", IMAGE)
    path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "config": {"dataset": "cifar10"}}, path)
    assert train.restore_model(train.read_checkpoint(tmp_path), IMAGE).prior is not None
    config = {
        "task": "image",
        "dataset": "standard",
        "ffn_type": "swiglu",
        "ffn_hidden": 523,
        "data": tmp_path,
    }
    model = train.build_model("cifar10", IMAGE, "swiglu")
    torch.save({"model": model.state_dict(), "config": config}, path)
    checkpoint = train.read_checkpoint(tmp_path)
    assert checkpoint["config"]["dataset"] == "cifar10"
    files = {"test.npy": "abc"}
    (tmp_path / "dataset_manifest.json").write_text(json.dumps({"files": files}))
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {}}))
    with pytest.raises(ValueError, match="differs"):
        reference_manifest(tmp_path, checkpoint, tmp_path)
    restored = train.restore_model(checkpoint, IMAGE)
    assert restored.prior is None
    config.update(ffn_hidden=314)
    torch.save({"config": config}, path)
    with pytest.raises(ValueError, match="width"):
        train.read_checkpoint(tmp_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_cubic_forward_and_gradient():
    pytest.importorskip("triton")
    from benchmarks._spline_cuda import Cubic

    x = torch.randn(2, 7, 13, device="cuda", requires_grad=True)
    knots = torch.linspace(-2.2, 2.2, 12, device="cuda").repeat(13, 1)
    expected, actual = basis(x, knots), Cubic.apply(x, knots)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x, grad), torch.autograd.grad(expected, x, grad))
