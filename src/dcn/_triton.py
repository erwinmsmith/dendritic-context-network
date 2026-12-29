"""FP32 inference kernels for the reference Transformer adapters. Loaded on demand."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compose(a, b, c, d):
    # Compose x -> a*x + b followed by x -> c*x + d.
    return c * a, c * b + d


@triton.jit
def _scan_kernel(W, P, OUT, T: tl.constexpr, NT: tl.constexpr, J: tl.constexpr):
    bid = tl.program_id(1)
    j = tl.program_id(0) * J + tl.arange(0, J)
    i = tl.arange(0, NT)
    mask = (i < T)[:, None]
    idx = (bid * T + i[:, None]) * 1024 + j[None, :]
    u = tl.load(W + idx, mask=mask, other=0.0)
    r = tl.load(W + idx + 512, mask=mask, other=0.0)
    v = r * tl.sigmoid(r)
    rs = tl.load(P + j)
    rd = tl.load(P + 512 + j)
    ds = tl.broadcast_to((1.0 - rs)[None, :], (NT, J))
    dd = tl.broadcast_to((1.0 - rd)[None, :], (NT, J))
    _, s = tl.associative_scan((ds, rs[None, :] * u), 0, _compose)
    _, d = tl.associative_scan((dd, rd[None, :] * v), 0, _compose)
    z = (
        tl.load(P + 1024 + j)[None, :] * s
        + tl.load(P + 1536 + j)[None, :] * d
        + tl.load(P + 2048 + j)[None, :]
        + tl.load(P + 2560 + j)[None, :] * s * v
    )
    tl.store(OUT + (bid * T + i[:, None]) * 512 + j[None, :], z, mask=mask)


@triton.jit
def _decode_kernel(H, A, WS, WD, P, PREV, STATE, Z, BLOCK: tl.constexpr):
    b = tl.program_id(1)
    x = tl.arange(0, 128)
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.load(H + b * 128 + x)
    a = tl.load(A + b * 128 + x)
    h = h - tl.sum(h, axis=0) * (1.0 / 128)
    a = a - tl.sum(a, axis=0) * (1.0 / 128)
    eta = tl.load(P + j)
    mu = tl.load(P + 512 + j)
    X = h[None, :] + eta[:, None] * a[None, :]
    Y = a[None, :] + mu[:, None] * h[None, :]
    den_s = 1.0 / tl.sqrt(tl.sum(X * X, axis=1) * (1.0 / 128) + 1.0e-5)
    den_d = 1.0 / tl.sqrt(tl.sum(Y * Y, axis=1) * (1.0 / 128) + 1.0e-5)
    si = tl.load(WS + j[:, None] * 128 + x[None, :])
    di = tl.load(WD + j[:, None] * 128 + x[None, :])
    u = tl.sum(si * X, axis=1) * den_s + tl.load(P + 2 * 512 + j)
    r = tl.sum(di * Y, axis=1) * den_d + tl.load(P + 3 * 512 + j)
    v = r * tl.sigmoid(r)
    rs = tl.load(P + 4 * 512 + j)
    rd = tl.load(P + 5 * 512 + j)
    s = tl.load(PREV + b * 1024 + j) * (1.0 - rs) + rs * u
    d = tl.load(PREV + b * 1024 + 512 + j) * (1.0 - rd) + rd * v
    tl.store(STATE + b * 1024 + j, s)
    tl.store(STATE + b * 1024 + 512 + j, d)
    # Original linear-gain cell, with its instantaneous v and accumulated d.
    z = (
        tl.load(P + 6 * 512 + j) * s
        + tl.load(P + 7 * 512 + j) * d
        + tl.load(P + 8 * 512 + j)
        + tl.load(P + 9 * 512 + j) * s * v
    )
    tl.store(Z + b * 512 + j, z)


def _check_inputs(x, *others):
    if not x.is_cuda or any(t.device != x.device or t.dtype != torch.float32 for t in (x, *others)):
        raise ValueError("Fused inference needs FP32 tensors on the same CUDA device. Disable autocast.")


def scan(projections, params):
    """Combine activation, both parallel prefix scans and gain in one launch."""
    _check_inputs(projections, params)
    batch, length, width = projections.shape
    if not batch or not 1 <= length <= 256 or width != 1024 or params.shape != (6, 512):
        raise ValueError("Expected a nonempty [batch, 1..256, 1024] projection and six coefficient rows")
    z = projections.new_empty(batch, length, 512)
    with torch.cuda.device(projections.device):
        _scan_kernel[(32, batch)](
            projections.contiguous(),
            params.contiguous(),
            z,
            T=length,
            NT=triton.next_power_of_2(length),
            J=16,
            num_warps=4,
        )
    return z


def decode(h, attention, ws, wd, params, previous):
    """Compute one new FFN feature vector and two new states per sequence."""
    _check_inputs(h, attention, ws, wd, params, previous)
    batch = h.size(0)
    if not batch or h.shape != (batch, 1, 128) or attention.shape != h.shape:
        raise ValueError("Fused decode expects one 128-dimensional token per sequence")
    if ws.shape != (512, 128) or wd.shape != ws.shape or params.shape != (10, 512):
        raise ValueError("Expected two 512 x 128 projections and ten coefficient rows")
    if previous.shape != (batch, 1, 1024):
        raise ValueError("Expected two cached 512-dimensional states per sequence")
    state = torch.empty_like(previous, memory_format=torch.contiguous_format)
    z = h.new_empty(batch, 1, 512)
    with torch.cuda.device(h.device):
        _decode_kernel[(64, batch)](
            h.contiguous(),
            attention.contiguous(),
            ws.contiguous(),
            wd.contiguous(),
            params.contiguous(),
            previous.contiguous(),
            state,
            z,
            BLOCK=8,
            num_warps=2,
        )
    return z, state
