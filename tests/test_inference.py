"""Check inference conversions against native models with nontrivial learned paths."""

import pytest
import torch

from dcn import TinyDiffusionTransformer, TinyLanguageModel
from dcn.inference import TokenCache, optimize


def _model(text, device, **kwargs):
    torch.manual_seed(704)
    model = TinyLanguageModel(131, **kwargs) if text else TinyDiffusionTransformer(**kwargs)
    with torch.no_grad():
        # The DiT readout and conditioning gates are zero at initialization. A
        # comparison at initialization would miss incorrect patch routing.
        if not text:
            model.readout.weight.normal_(0, 0.03)
        for block in model.blocks:
            layer = block.ffn.layer
            for param in (layer.alpha, layer.beta, layer.bias, layer.logit_lambda_s, layer.logit_lambda_d):
                param.normal_(0, 0.4)
            if text:
                block.mu.normal_()
                block.eta.normal_()
                block.norm2.bias.normal_(0, 0.2)
                block.norm2.weight.uniform_(0.5, 1.5)
            else:
                block.theta.normal_()
                block.condition[-1].bias.normal_(0, 0.3)
    return model.eval().to(device)


def _check_cached(model, fast, tokens, prefix):
    expected = model(tokens)
    cache = TokenCache(fast)
    outputs = [cache(tokens[:, :prefix])]
    for i in range(prefix, tokens.size(1)):
        outputs.append(cache(tokens[:, i : i + 1]))
    assert cache.length == tokens.size(1)
    torch.testing.assert_close(torch.cat(outputs, 1), expected[:, prefix - 1 :], atol=3e-5, rtol=1e-4)
    cache.clear()
    assert cache.length == 0
    torch.testing.assert_close(cache(tokens[:1]), expected[:1, -1:], atol=3e-5, rtol=1e-4)


@torch.inference_mode()
def test_packed_text_and_incremental_logits():
    model = _model(True, "cpu", width=32, heads=2, hidden=128, length=17, layers=2)
    fast = optimize(model)
    tokens = torch.randint(0, 131, (3, 17))
    torch.testing.assert_close(fast(tokens), model(tokens), atol=3e-6, rtol=1e-4)
    for prefix in (1, 7, 17):
        _check_cached(model, fast, tokens, prefix)


def test_conversion_keeps_training_model_and_tied_embedding_intact():
    model = _model(True, "cpu", layers=1).train()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    fast = optimize(model)
    assert model.training and not fast.training
    assert all(p.requires_grad for p in model.parameters())
    assert not any(p.requires_grad for p in fast.parameters())
    assert fast.embedding.weight is fast.readout.weight
    assert fast.embedding.weight.data_ptr() != model.embedding.weight.data_ptr()
    torch.testing.assert_close(before, model.state_dict(), rtol=0, atol=0)


def test_cache_bounds_and_batch_changes():
    model = _model(True, "cpu", layers=1, length=5)
    cache = TokenCache(optimize(model))
    ids = torch.ones(2, 3, dtype=torch.long)
    with pytest.raises(ValueError, match="nonempty"):
        cache(ids[:, :0])
    cache(ids)
    with pytest.raises(ValueError, match="one token"):
        cache(ids[:, :2])
    with pytest.raises(ValueError, match="batch"):
        cache(ids[:1, :1])
    assert cache.length == 3
    cache(ids[:, :1])
    cache(ids[:, :1])
    with pytest.raises(ValueError, match="context length"):
        cache(ids[:, :1])


def test_invalid_conversions():
    model = TinyLanguageModel(131, layers=1)
    with pytest.raises(ValueError, match="CUDA"):
        optimize(model, "scan")
    with pytest.raises(ValueError, match="CUDA"):
        optimize(model, "decode")
    with pytest.raises(ValueError, match="TinyLanguageModel"):
        optimize(TinyDiffusionTransformer(layers=1), "decode")
    with pytest.raises(ValueError, match="packed"):
        TokenCache(model)
    with pytest.raises(ValueError, match="original"):
        optimize(optimize(model))
    with pytest.raises(ValueError, match="FP32"):
        optimize(model.half())


@pytest.mark.parametrize("backend", ["packed", "scan"])
@torch.inference_mode()
def test_denoising(backend):
    device = "cpu" if backend == "packed" else _cuda()
    model = _model(False, device, layers=2)
    inputs = (
        torch.randn(3, 3, 32, 32, device=device),
        torch.tensor([1, 48, 99], device=device),
        torch.tensor([1, 7, 3], device=device),
    )
    fast = optimize(model, backend)
    torch.testing.assert_close(fast(*inputs), model(*inputs), atol=3e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="TinyLanguageModel"):
        TokenCache(fast)


def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    return "cuda"


@torch.inference_mode()
def test_fused_scan_and_cached_decode():
    device = _cuda()
    model = _model(True, device, layers=2)
    scan = optimize(model, "scan")
    tokens = torch.randint(0, 131, (2, 256), device=device)
    for length in (1, 33, 256):
        batch = tokens[:, :length]
        torch.testing.assert_close(scan(batch), model(batch), atol=3e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="packed"):
        TokenCache(scan)
    decoder = optimize(model, "decode")
    _check_cached(model, decoder, tokens[:, :33], 1)
    _check_cached(model, decoder, tokens, 251)
    with pytest.raises(ValueError, match="width"):
        optimize(TinyLanguageModel(131, width=64).to(device), "decode")
