"""Inference-only copies of the DCN language and diffusion Transformers."""

from copy import deepcopy
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from .diffusion import TinyDiffusionTransformer
from .transformer import (
    TinyLanguageModel,
    TransformerBlock,
    directional_views,
    grouped_projection,
    paired_input_weights,
    parallel_leaky_scan,
)


class _InferenceBlock(nn.Module):
    """Replace just the DCN part of a copied block. No training parameters are shared."""

    def __init__(self, block, backend):
        super().__init__()
        self.backend = backend
        self.attn = block.attn
        self.norm1 = block.norm1
        self.condition = block.condition
        self.out = block.ffn.network.readout
        layer = block.ffn.layer
        # Row order is shared with both Triton kernels.
        params = (layer.lambda_s, layer.lambda_d, layer.alpha, layer.beta, layer.bias, layer.gamma)
        if self.condition is None:
            self.eps = block.norm2.eps
            hidden = layer.soma.out_features
            eta = block.eta.repeat_interleave(hidden // block.eta.numel())
            slow, fast = block.mu.view(-1, 2).unbind(1)
            mu = torch.lerp(slow[:, None], fast[:, None], layer.lambda_d.view(len(slow), -1)).flatten()

            # Fold only the fixed affine part of the soma LayerNorm. The variance
            # of each mixture is input dependent and must be computed at runtime.
            layer.soma.bias.copy_(layer.soma(block.norm2.bias))
            layer.soma.weight.mul_(block.norm2.weight)
            if backend == "decode":
                self.soma, self.dendrite = layer.soma, layer.dendrite
                params = (eta, mu, self.soma.bias, self.dendrite.bias, *params)
            else:
                ones = torch.ones_like(eta)
                a, b = torch.cat((ones, mu)), torch.cat((eta, ones))
                weights = torch.cat((layer.soma.weight, layer.dendrite.weight))
                self.register_buffer(
                    "projection", torch.cat((a[:, None] * weights, b[:, None] * weights), 1)
                )
                self.register_buffer("variance", torch.stack((a.square(), 2 * a * b, b.square()), 1))
                self.register_buffer("bias", torch.cat((layer.soma.bias, layer.dendrite.bias)))
        else:
            self.norm2 = block.norm2
            self._pack_image(block, layer)
        self.register_buffer("params", torch.stack(params))

    def _pack_image(self, block, layer):
        # Eight equal banks: four attention banks and one for each neighbor.
        ws, wd = paired_input_weights(
            block.theta, block.input_signs, layer.soma.weight, layer.dendrite.weight
        )
        proj = torch.cat([w.view(8, -1, w.size(1)) for w in (ws, wd)], dim=1)
        bias = torch.cat([l.bias.view(8, -1) for l in (layer.soma, layer.dendrite)], dim=1)
        self.register_buffer("projection", proj.transpose(1, 2).contiguous())
        self.register_buffer("bias", bias[:, None, :].contiguous())

        # Route indices into [patch stream, attention stream] in the same order
        # as the training implementation, including both condition positions.
        ids = torch.arange(66).view(1, 66, 1)
        attention, *neighbors = directional_views(ids, ids + 66)
        route = torch.cat([attention] * 4 + neighbors, 1).flatten()
        self.register_buffer("route", route.to(ws.device))

    def _image_projection(self, x, attention):
        batch, length, width = x.shape
        c = F.layer_norm(attention, (width,))
        contexts = torch.cat((x, c), 1).index_select(1, self.route).view(batch, 8, length, width)
        pairs = torch.cat((x[:, None].expand(-1, 8, -1, -1), contexts), -1)
        inputs = pairs.transpose(0, 1).reshape(8, batch * length, 2 * width)
        out = torch.bmm(inputs, self.projection) + self.bias
        # Restore [all soma units, all dendritic units] for the scan.
        return out.view(8, batch, length, 2, -1).permute(1, 2, 3, 0, 4).reshape(batch, length, -1)

    def _text_projection(self, h, attention):
        if self.backend == "decode":
            # Prefill uses the compact weights also used by the one-token kernel.
            eta, mu = self.params[:2]
            u = grouped_projection(h, attention, eta, self.soma, eps=self.eps)
            r = grouped_projection(attention, h, mu, self.dendrite)
            return torch.cat((u, r), -1)
        x = h - h.mean(-1, keepdim=True)
        y = attention - attention.mean(-1, keepdim=True)
        moments = torch.stack((x.square().mean(-1), (x * y).mean(-1), y.square().mean(-1)), -1)
        var = F.linear(moments, self.variance)
        raw = F.linear(torch.cat((x, y), -1), self.projection)
        return torch.addcmul(self.bias, raw, torch.rsqrt(var.clamp_min_(0).add_(self.eps)))

    def _integrate(self, projections, previous=None):
        if self.backend == "scan":
            from ._triton import scan

            return self.out(scan(projections, self.params)), None

        u, r = projections.chunk(2, dim=-1)
        v = F.silu(r)
        rate = self.params[-6:-4].flatten()
        alpha, beta, bias, gamma = self.params[-4:]
        candidates = torch.cat((u, v), -1)
        if previous is None:
            states = parallel_leaky_scan(candidates, rate)
        else:
            states = rate * candidates + (1 - rate) * previous
        s, d = states.chunk(2, dim=-1)
        z = alpha * s + beta * d + bias + gamma * s * v
        return self.out(z), states

    def text_ffn(self, h, attention, previous=None):
        if self.backend == "decode" and previous is not None:
            from ._triton import decode

            z, state = decode(h, attention, self.soma.weight, self.dendrite.weight, self.params, previous)
            return self.out(z), state
        return self._integrate(self._text_projection(h, attention), previous)

    def forward(self, h, context=None):
        if self.condition is None:
            attention = self.attn(self.norm1(h))
            return h + attention + self.text_ffn(h, attention)[0]

        shift1, scale1, gate1, shift2, scale2, gate2 = self.condition(context).unsqueeze(1).chunk(6, -1)
        attention = self.attn(self.norm1(h) * (1 + scale1) + shift1)
        h = h + gate1 * attention
        x = self.norm2(h) * (1 + scale2) + shift2
        return h + gate2 * self._integrate(self._image_projection(x, attention))[0]


@torch.no_grad()
def optimize(
    model: TinyLanguageModel | TinyDiffusionTransformer,
    backend: Literal["packed", "scan", "decode"] = "packed",
):
    """Return a frozen FP32 copy with precomputed projections.

    'packed' uses PyTorch. 'scan' fuses full-sequence or image scans on CUDA.
    'decode' fuses one-token updates on CUDA when used with TokenCache.
    Call this after loading the original checkpoint and selecting the device.
    """
    if backend not in ("packed", "scan", "decode"):
        raise ValueError("Choose 'packed', 'scan' or 'decode'")
    if not isinstance(model, (TinyLanguageModel, TinyDiffusionTransformer)):
        raise TypeError("Expected a TinyLanguageModel or TinyDiffusionTransformer")
    if not all(isinstance(b, TransformerBlock) for b in model.blocks):
        raise ValueError("Pass the original model to optimize, before any inference conversion")
    if any(b.single_input for b in model.blocks):
        raise ValueError(
            "DCN optimizations require DCN blocks. Use single-input models directly in eval mode."
        )
    if backend == "decode" and not isinstance(model, TinyLanguageModel):
        raise ValueError("The decode backend requires a TinyLanguageModel")
    device = model.position.device
    for t in (*model.parameters(), *model.buffers()):
        if t.device != device or (t.is_floating_point() and t.dtype != torch.float32):
            raise ValueError("Move the entire model to one device and use FP32 before conversion")
    if torch.is_autocast_enabled(device.type):
        raise ValueError("Disable autocast for FP32 inference conversion")
    if backend != "packed":
        if device.type != "cuda":
            raise ValueError("Triton inference requires CUDA. Use 'packed' on CPU.")
        if any(b.ffn.layer.soma.weight.shape != (512, 128) or b.norm2.eps != 1e-5 for b in model.blocks):
            raise ValueError("Triton requires width=128, hidden=512 and LayerNorm eps=1e-5")
        try:
            from . import _triton  # noqa: F401
        except ImportError as exc:
            raise ImportError("Install a compatible Triton build or choose backend='packed'") from exc

    result = deepcopy(model)
    for i, block in enumerate(result.blocks):
        result.blocks[i] = _InferenceBlock(block, backend)
    return result.eval().requires_grad_(False)


class TokenCache:
    """One batch of unpadded text. Pass the whole prefix, then one token per call."""

    def __init__(self, model: TinyLanguageModel):
        if not isinstance(model, TinyLanguageModel) or not all(
            (isinstance(b, _InferenceBlock) and b.backend in ("packed", "decode"))
            or (isinstance(b, TransformerBlock) and b.single_input)
            for b in model.blocks
        ):
            raise ValueError(
                "Use a single-input TinyLanguageModel or a DCN converted with 'packed' or 'decode'"
            )
        self.model = model
        self.clear()

    def clear(self):
        """Discard the KV cache and both DCN states for every layer."""
        self.length = 0
        self._layers = []

    @torch.inference_mode()
    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        """Return the last position's logits, shaped [batch, 1, vocabulary]."""
        model = self.model
        if ids.ndim != 2 or ids.numel() == 0:
            raise ValueError("Expected a nonempty [batch, tokens] tensor")
        batch, n = ids.shape
        start, end = self.length, self.length + n
        if start and (n != 1 or batch != self._layers[0][0].size(1)):
            raise ValueError("Pass one token per sequence or clear the cache before a new batch")
        if end > model.length:
            raise ValueError("Sequence exceeds configured context length")
        if model.training or torch.is_autocast_enabled(model.position.device.type):
            raise ValueError("Use eval mode with autocast disabled for cached inference")

        h = model.embedding(ids) + model.position[:, start:end]
        width = h.size(-1)
        layers = []
        for i, block in enumerate(model.blocks):
            heads = block.attn.heads
            if start:
                kv, previous = self._layers[i]
            else:
                kv = h.new_empty((2, batch, heads, model.length, width // heads))
                previous = None
            qkv = block.attn.qkv(block.norm1(h)).view(batch, n, 3, heads, width // heads)
            q, k, v = qkv.permute(2, 0, 3, 1, 4)
            keys, values = kv.unbind(0)
            keys[:, :, start:end].copy_(k)
            values[:, :, start:end].copy_(v)
            # A single new query can attend to every filled position, including itself.
            attended = F.scaled_dot_product_attention(
                q, keys[:, :, :end], values[:, :, :end], is_causal=start == 0
            )
            attention = block.attn.proj(attended.transpose(1, 2).reshape(batch, n, width))
            if isinstance(block, TransformerBlock):
                # A tokenwise FFN only needs the attention KV cache.
                h = block.text_residual(h, attention)
                layers.append((kv, None))
                continue
            y, states = block.text_ffn(h, attention, previous)
            h = h + attention + y
            # Clone the prefix tail so the cache never holds the complete scan.
            layers.append((kv, states if start else states[:, -1:].clone()))

        self._layers = layers
        self.length = end
        return model.readout(model.norm(h[:, -1:]))
