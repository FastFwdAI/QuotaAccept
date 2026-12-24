"""Scale of K-SEQ on the GPU.

After sorting by p / q, beta(t) = p(below t) / t + q(above t) on each interval between ratios. The equation for rho
changes sign once, so a search locates the interval and a second search solves on it with three scalar masses.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _ratios(P, Q, R, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    p = tl.load(P + i, i < N, 0.)
    q = tl.load(Q + i, i < N, 0.)
    tl.store(R + i, tl.where(q > 0., p / q, float("inf")), i < N)


@triton.jit
def _gather(P, Q, Order, LowP, HighP, HighQ, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.load(Order + i, i < N, 0)
    p = tl.load(P + j, i < N, 0.)
    q = tl.load(Q + j, i < N, 0.)
    tl.store(LowP + i, p, i < N)
    tl.store(HighP + (N - 1 - i), p, i < N)
    tl.store(HighQ + (N - 1 - i), q, i < N)


@triton.jit
def _below_root(t, pl, ph, qh, K: tl.constexpr):
    # Small beta: divide by beta through the geometric sum. Large beta: compare the two miss masses.
    beta = pl / t + qh
    u = tl.maximum(1. - beta, 0.)
    power = u
    h = u * 0. + 1.
    for _ in tl.static_range(K - 1):
        h += power
        power *= u
    return tl.where(beta < 0.25, h > t, ph - t * qh > power)


@triton.jit
def _root(R, LowP, HighP, HighQ, Out, N: tl.constexpr, K: tl.constexpr, STEPS: tl.constexpr):
    lane = tl.arange(0, 32)
    lo = tl.full((), 0, tl.int32)
    hi = tl.full((), N, tl.int32)
    for _ in range(STEPS):
        i = lo + ((hi - lo) * (lane + 1)) // 32
        valid = i < hi
        r = tl.load(R + i, valid, float("inf"))
        pl = tl.load(LowP + i - 1, valid & (i > 0), 0.)
        ph = tl.load(HighP + (N - 1 - i), valid, 0.)
        qh = tl.load(HighQ + (N - 1 - i), valid, 0.)
        t = tl.maximum(1., tl.minimum(r, K * 1.))
        below = (r < 1.) | ((r < K) & _below_root(t, pl, ph, qh, K))
        lo = tl.max(tl.where(valid & below, i + 1, lo), 0)
        hi = tl.min(tl.where(valid & (~below), i, hi), 0)
    left = tl.maximum(1., tl.load(R + lo - 1, lo > 0, 1.))
    right = tl.minimum(K * 1., tl.load(R + lo, lo < N, K * 1.))
    pl = tl.load(LowP + lo - 1, lo > 0, 0.)
    ph = tl.load(HighP + (N - 1 - lo), lo < N, 0.)
    qh = tl.load(HighQ + (N - 1 - lo), lo < N, 0.)
    fraction = lane.to(tl.float64) * 0.03125
    for _ in range(12):
        t = left + (right - left) * fraction
        below = _below_root(t, pl, ph, qh, K)
        left = tl.max(tl.where(below, t, left), 0)
        right = tl.min(tl.where(below, right, t), 0)
    beta = pl / right + qh
    tl.store(Out, tl.where(beta > 0., right, 1.))
    tl.store(Out + 1, beta)


def solve_scale_sorted(p, q, b):
    """[rho, beta] for b >= 2 candidates."""
    n = p.numel()
    grid = (triton.cdiv(n, 512),)
    ratio = torch.empty_like(p)
    _ratios[grid](p, q, ratio, n, B=512)
    ratio, order = torch.sort(ratio)
    low_p, high_p, high_q = (torch.empty_like(p) for _ in range(3))
    _gather[grid](p, q, order, low_p, high_p, high_q, n, B=512)
    out = p.new_empty(2)
    _root[(1,)](ratio, low_p.cumsum(0), high_p.cumsum(0), high_q.cumsum(0), out, N=n, K=b,
                STEPS=(n.bit_length() + 4) // 5, num_warps=1, num_stages=1, enable_fp_fusion=False)
    return out
