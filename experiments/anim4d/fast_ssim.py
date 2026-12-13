"""Specialized FP32 Gaussian SSIM for a differentiable render and a fixed target."""

import torch
import triton
import triton.language as tl


@triton.jit
def _moments(
    X, Y, G, M, H: tl.constexpr, W: tl.constexpr, N: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(1)
    x = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.full((B,), 0.0, tl.float32)
    b = tl.full((B,), 0.0, tl.float32)
    c = tl.full((B,), 0.0, tl.float32)
    d = tl.full((B,), 0.0, tl.float32)
    e = tl.full((B,), 0.0, tl.float32)
    for i in tl.static_range(11):
        col = x + i - 5
        ok = (col >= 0) & (col < W)
        u = tl.load(X + row * W + col, ok, 0.0)
        v = tl.load(Y + row * W + col, ok, 0.0)
        k = tl.load(G + i)
        a += u * k
        b += v * k
        c += (u * u) * k
        d += (v * v) * k
        e += (u * v) * k
    idx = row * W + x
    tl.store(M + idx, a, x < W)
    tl.store(M + N + idx, b, x < W)
    tl.store(M + 2 * N + idx, c, x < W)
    tl.store(M + 3 * N + idx, d, x < W)
    tl.store(M + 4 * N + idx, e, x < W)


@triton.jit
def _score(
    M, G, S, D, H: tl.constexpr, W: tl.constexpr, N: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(1)
    x = tl.program_id(0) * B + tl.arange(0, B)
    idx = row * W + x
    a = tl.full((B,), 0.0, tl.float32)
    b = tl.full((B,), 0.0, tl.float32)
    c = tl.full((B,), 0.0, tl.float32)
    d = tl.full((B,), 0.0, tl.float32)
    e = tl.full((B,), 0.0, tl.float32)
    for i in tl.static_range(11):
        y = row % H + i - 5
        j = idx + (i - 5) * W
        ok = (x < W) & (y >= 0) & (y < H)
        k = tl.load(G + i)
        a += tl.load(M + j, ok, 0.0) * k
        b += tl.load(M + N + j, ok, 0.0) * k
        c += tl.load(M + 2 * N + j, ok, 0.0) * k
        d += tl.load(M + 3 * N + j, ok, 0.0) * k
        e += tl.load(M + 4 * N + j, ok, 0.0) * k
    p = 2 * a * b + 0.0001
    q = 2 * (e - a * b) + 0.0009
    r = a * a + b * b + 0.0001
    s = (c - a * a) + (d - b * b) + 0.0009
    f = (p * q) / (r * s)
    tl.store(S + idx, f, x < W)
    # Local derivatives wrt E[x], E[x²] and E[xy] before the adjoint blur.
    tl.store(D + idx, 2 * (b * (q - p) / (r * s) + f * a * (1 / s - 1 / r)), x < W)
    tl.store(D + N + idx, -f / s, x < W)
    tl.store(D + 2 * N + idx, 2 * p / (r * s), x < W)


@triton.jit
def _adjoint(
    D,
    G,
    Out,
    X,
    Y,
    Grad,
    H: tl.constexpr,
    W: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    LAST: tl.constexpr,
):
    row = tl.program_id(1)
    x = tl.program_id(0) * B + tl.arange(0, B)
    idx = row * W + x
    a = tl.full((B,), 0.0, tl.float32)
    b = tl.full((B,), 0.0, tl.float32)
    c = tl.full((B,), 0.0, tl.float32)
    for i in tl.static_range(11):
        if LAST:
            j = idx + i - 5
            ok = (x + i - 5 >= 0) & (x + i - 5 < W)
        else:
            j = idx + (i - 5) * W
            ok = (x < W) & (row % H + i - 5 >= 0) & (row % H + i - 5 < H)
        k = tl.load(G + i)
        a += tl.load(D + j, ok, 0.0) * k
        b += tl.load(D + N + j, ok, 0.0) * k
        c += tl.load(D + 2 * N + j, ok, 0.0) * k
    if LAST:
        u = tl.load(X + idx, x < W, 0.0)
        v = tl.load(Y + idx, x < W, 0.0)
        tl.store(Out + idx, (a + 2 * u * b + v * c) * (tl.load(Grad) / N), x < W)
    else:
        tl.store(Out + idx, a, x < W)
        tl.store(Out + N + idx, b, x < W)
        tl.store(Out + 2 * N + idx, c, x < W)


class _SSIM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        h, w = x.shape[-2:]
        n = x.numel()
        grid = (triton.cdiv(w, 128), n // w)
        g = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
        g = torch.exp(-g.square() / 4.5)
        g /= g.sum()
        moments = x.new_empty((5, n))
        deriv = x.new_empty((3, n))
        score = torch.empty_like(x)
        _moments[grid](x, y, g, moments, h, w, n, 128, enable_fp_fusion=False)
        _score[grid](moments, g, score, deriv, h, w, n, 128, enable_fp_fusion=False)
        ctx.save_for_backward(x, y, g, deriv)
        return score.mean()

    @staticmethod
    def backward(ctx, grad):
        x, y, g, deriv = ctx.saved_tensors
        h, w = x.shape[-2:]
        n = x.numel()
        grid = (triton.cdiv(w, 128), n // w)
        tmp = torch.empty_like(deriv)
        dx = torch.empty_like(x)
        _adjoint[grid](deriv, g, tmp, x, y, grad, h, w, n, 128, False)
        _adjoint[grid](tmp, g, dx, x, y, grad, h, w, n, 128, True)
        return dx, None


def fast_ssim(x, y):
    if (
        x.shape != y.shape
        or x.ndim != 4
        or x.dtype != torch.float32
        or y.dtype != x.dtype
        or not x.is_cuda
        or x.device != y.device
        or y.requires_grad
        or x.numel() >= 2**28
        or not x.numel()
        or x.numel() // x.size(-1) >= 65536
    ):
        raise ValueError("Expected bounded FP32 CUDA batches and a fixed target")
    with torch.cuda.device(x.device):
        return _SSIM.apply(x.contiguous(), y.contiguous())
