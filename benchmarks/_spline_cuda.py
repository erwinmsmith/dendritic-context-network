"""FP32 cubic B-spline evaluation and its input gradient on CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _spline(X, T, G, O, N, D: tl.constexpr, BACK: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < N
    x = tl.load(X + i, m, 0.0)[:, None]
    j = tl.arange(0, 8)[None, :]
    p = (i % D)[:, None] * 12 + j
    a = tl.load(T + p)
    b = tl.load(T + p + 1)
    c = tl.load(T + p + 2)
    d = tl.load(T + p + 3)
    e = tl.load(T + p + 4)
    ab = tl.where((x >= a) & (x < b), (x - a) / (b - a), 0.0) + tl.where(
        (x >= b) & (x < c), (c - x) / (c - b), 0.0
    )
    bc = tl.where((x >= b) & (x < c), (x - b) / (c - b), 0.0) + tl.where(
        (x >= c) & (x < d), (d - x) / (d - c), 0.0
    )
    cd = tl.where((x >= c) & (x < d), (x - c) / (d - c), 0.0) + tl.where(
        (x >= d) & (x < e), (e - x) / (e - d), 0.0
    )
    l = ((x - a) / (c - a) * ab + (d - x) / (d - b) * bc) / (d - a)
    r = ((x - b) / (d - b) * bc + (e - x) / (e - c) * cd) / (e - b)
    index = i[:, None] * 8 + j
    if BACK:
        dy = tl.load(G + index, m[:, None], 0.0)
        tl.store(O + i, tl.sum(3.0 * (l - r) * dy, axis=1), m)
    else:
        tl.store(O + index, (x - a) * l + (e - x) * r, m[:, None])


class Cubic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, t):
        x = x.contiguous()
        ctx.save_for_backward(x, t)
        y = x.new_empty((*x.shape, 8))
        _spline[(triton.cdiv(x.numel(), 64),)](x, t, x, y, x.numel(), x.size(-1), False, 64)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, t = ctx.saved_tensors
        dx = torch.empty_like(x)
        _spline[(triton.cdiv(x.numel(), 64),)](x, t, dy.contiguous(), dx, x.numel(), x.size(-1), True, 64)
        return dx, None
