"""One pass over the vocabulary that groups tokens by the ratio r = p / q.

Each of the 64 buckets stores its masses under p and q and its smallest and largest ratio:
  0        p = 0 < q
  1..31    log-spaced ratios below 1/2
  32..61   evenly spaced ratios in [1/2, b + 2]
  62       ratios above b + 2
  63       q = 0
The bounds in bounds.py hold for any assignment of tokens to buckets.
"""
import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

BUCKETS = 64
LOG = 31
LINEAR = BUCKETS - 3 - LOG
SPLIT = 0.5
LOWEST = math.log2(1e-8)
BLOCK = 512
INF_BITS = 0x7FF0000000000000


def _scales(b):
    return LOG / (math.log2(SPLIT) - LOWEST), LINEAR / (b + 2 - SPLIT)


if triton is not None:
    @triton.jit
    def _bucket_kernel(P, Q, Mass, Range, V, R, LO, LOG_SCALE, MID, LIN_SCALE,
                       B: tl.constexpr, S: tl.constexpr, N_LOG: tl.constexpr, N_LIN: tl.constexpr):
        # Every program writes to its own row. Ratios are nonnegative, so their bit patterns are ordered like
        # their values and integer atomics give the range.
        pid = tl.program_id(0)
        i = pid * B + tl.arange(0, B)
        valid = i < V
        p = tl.load(P + i, mask=valid, other=0.0)
        q = tl.load(Q + i, mask=valid, other=0.0)
        support = q > 0.0
        r = tl.where(support, p / tl.where(support, q, 1.0), 0.0)
        rf = r.to(tl.float32)
        log_id = tl.floor((tl.log2(tl.maximum(rf, 1e-30)) - LO) * LOG_SCALE)
        log_id = tl.minimum(tl.maximum(log_id, 0.0), N_LOG - 1.0)
        lin_id = tl.floor((rf - MID) * LIN_SCALE)
        lin_id = tl.minimum(tl.maximum(lin_id, 0.0), N_LIN - 1.0)
        slot = tl.where(rf < MID, 1.0 + log_id, 1.0 + N_LOG + lin_id).to(tl.int32)
        slot = tl.where(r > R, S - 2, slot)
        slot = tl.where(p > 0.0, slot, 0)
        slot = tl.where(support, slot, S - 1)
        bits = r.to(tl.int64, bitcast=True)
        row = pid * 2 * S
        tl.atomic_add(Mass + row + slot, p, mask=valid)
        tl.atomic_add(Mass + row + S + slot, q, mask=valid)
        tl.atomic_min(Range + row + slot, bits, mask=valid)
        tl.atomic_max(Range + row + S + slot, bits, mask=valid)


def _buckets_triton(p, q, b):
    log_scale, lin_scale = _scales(b)
    V = p.numel()
    programs = triton.cdiv(V, BLOCK)
    mass = torch.zeros(programs, 2, BUCKETS, dtype=torch.float64, device=p.device)
    span = torch.empty(programs, 2, BUCKETS, dtype=torch.int64, device=p.device)
    span[:, 0] = INF_BITS
    span[:, 1] = 0
    _bucket_kernel[(programs,)](p, q, mass, span, V, float(b + 2), LOWEST, log_scale, SPLIT, lin_scale,
                                B=BLOCK, S=BUCKETS, N_LOG=LOG, N_LIN=LINEAR, num_warps=4)
    P, Q = mass.sum(0)
    lo = span[:, 0].amin(0).view(torch.float64)
    hi = span[:, 1].amax(0).view(torch.float64)
    return P, Q, lo, torch.where(Q > 0, hi, torch.full_like(hi, -math.inf))


def _buckets_torch(p, q, b):
    log_scale, lin_scale = _scales(b)
    support = q > 0
    r = torch.where(support, p / torch.where(support, q, torch.ones_like(q)), torch.zeros_like(q))
    rf = r.float()
    log_id = ((rf.clamp_min(1e-30).log2() - LOWEST) * log_scale).floor().clamp(0, LOG - 1)
    lin_id = ((rf - SPLIT) * lin_scale).floor().clamp(0, LINEAR - 1)
    slot = torch.where(rf < SPLIT, 1 + log_id, 1 + LOG + lin_id).long()
    slot = torch.where(r > b + 2, BUCKETS - 2, slot)
    slot = torch.where(p > 0, slot, 0)
    slot = torch.where(support, slot, BUCKETS - 1)
    zeros = torch.zeros(BUCKETS, dtype=torch.float64, device=p.device)
    return (zeros.index_add(0, slot, p), zeros.index_add(0, slot, q),
            (zeros + math.inf).scatter_reduce(0, slot, r, "amin"),
            (zeros - math.inf).scatter_reduce(0, slot, r, "amax"))


def bucket_pass(p, q, candidates):
    """Flat vector [P, Q, smallest ratio, largest ratio, p(candidates), q(candidates), sum p, sum q].

    Everything except the two sums refers to the normalized laws.
    """
    P, Q, lo, hi = (_buckets_triton if triton is not None and p.is_cuda else _buckets_torch)(p, q, candidates.numel())
    sp, sq = P.sum(), Q.sum()
    scale = sq / sp
    return torch.cat([P / sp, Q / sq, lo * scale, hi * scale, p[candidates] / sp, q[candidates] / sq,
                      sp[None], sq[None]])
