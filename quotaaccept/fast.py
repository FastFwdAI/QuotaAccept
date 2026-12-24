"""QuotaAccept without sorting the vocabulary at every node.

One bucket pass gives intervals [D_j^-, D_j^+] for all thresholds. Check j accepts X_j = y iff

    r(y) > (1 - u) D_{j+1} + u D_j,

which the intervals usually decide. The exact thresholds are computed, at most once per node, only for a uniform u that
falls between the two bounds. The output law and the acceptance probability are those of Algorithm 1.
"""
import torch

from .bounds import rounding_margin, threshold_bounds
from .buckets import BUCKETS, bucket_pass
from .graphs import GRAPHS
from .rule import accept_probability, sample, solve_thresholds

EPS = 1e-12
TINY = 1e-290
MAX_PROPOSALS = 8


def check_inputs(p, q, candidates):
    if p.dtype != torch.float64 or q.dtype != torch.float64:
        raise TypeError("p and q must be float64")
    if p.ndim != 1 or p.shape != q.shape or p.device != q.device:
        raise ValueError("p and q must be vectors of equal length on one device")
    candidates = [int(y) for y in candidates]
    if not candidates:
        raise ValueError("at least one candidate is required")
    if min(candidates) < 0 or max(candidates) >= p.numel():
        raise IndexError("candidate outside the vocabulary")
    return candidates


def token_ids(ids, device):
    ids = torch.tensor(ids, dtype=torch.long)
    return ids.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else ids.to(device)


def single_step(p, q, y, rng):
    """b = 1: accept with probability min{1, p(y) / q(y)}, otherwise draw from (p - q)_+."""
    sums = torch.stack([p.sum(), q.sum()])
    py, qy, sp, sq = torch.cat([p[y:y + 1], q[y:y + 1], sums]).tolist()
    if qy <= 0:
        raise ValueError("candidate has zero probability under q")
    if rng.random() < min(1.0, (py / sp) / (qy / sq)):
        return 0, y
    p, q = p / sums[0], q / sums[1]
    rest = (p - q).clamp_min(0.0)
    return -1, sample(torch.where(rest.sum() > 0, rest, p), rng)


def _solve(b):
    def solve(p, q):
        return solve_thresholds(p / p.sum(), q / q.sum(), b)[1]
    return solve


def decide(r, u, j, D_lo, D_hi):
    """1: accept, -1: reject, 0: the intervals do not decide."""
    if u >= 1.0 - EPS:
        return 0
    if j == 0:                                      # D_1 - D_2 = 1
        high, low = D_hi[1] + u, D_lo[1] + u
    else:
        high = (1.0 - u) * D_hi[j + 1] + u * D_hi[j]
        low = (1.0 - u) * D_lo[j + 1] + u * D_lo[j]
    if r > high + EPS * (1.0 + high):
        return 1
    if r <= low - EPS * (1.0 + low):
        return -1
    return 0


class QuotaAccept:
    """Node verifier. verifier(p, q, candidates, rng) -> (j, token), with j = -1 for a fallback token.

    p, q        float64 vectors on one device
    candidates  token ids drawn i.i.d. from q, in draw order, duplicates kept
    rng         numpy.random.Generator
    """
    name = "quotaaccept"

    def __init__(self):
        self.nodes = 0
        self.exact_solves = 0

    def __call__(self, p, q, candidates, rng):
        candidates = check_inputs(p, q, candidates)
        b = len(candidates)
        self.nodes += 1
        if b == 1:
            return single_step(p, q, candidates[0], rng)

        if len(set(candidates)) == 1:
            y = candidates[0]
            py, qy, sp, sq = torch.stack([p[y], q[y], p.sum(), q.sum()]).tolist()
            if qy > 0 and py / sp >= (1.0 + EPS) * (qy / sq):
                return 0, y

        out = GRAPHS(("buckets", b), bucket_pass, p, q, token_ids(candidates, p.device)).cpu().numpy()
        P, Q, lo, hi = out[:4 * BUCKETS].reshape(4, BUCKETS)
        tail = out[4 * BUCKETS:].tolist()
        py, qy, (sp, sq) = tail[:b], tail[b:2 * b], tail[2 * b:]
        if min(qy) <= 0:
            raise ValueError("candidate has zero probability under q")
        x_lo, _, D_lo, D_hi = threshold_bounds(P, Q, lo, hi, b, rounding_margin(p.numel(), b))

        D = None
        for j, y in enumerate(candidates):
            if D is None:
                # If the remaining candidates are all y and r(y) >= min{1, D_b}, one of the checks j, ..., b accepts y.
                if len(set(candidates[j:])) == 1 and py[j] >= (1.0 + EPS) * min(1.0, D_hi[b - 1]) * qy[j]:
                    return j, y
                u = rng.random()
                width = 1.0 if j == 0 else max(x_lo, D_lo[j] - D_hi[j + 1])
                verdict = decide(py[j] / qy[j], u, j, D_lo, D_hi) if qy[j] * width >= TINY else 0
                if verdict > 0:
                    return j, y
                if verdict < 0:
                    continue
                D = self._thresholds(p, q, b)
            else:
                u = rng.random()
            if u < accept_probability(py[j], qy[j], D, j):
                return j, y
        return -1, self._fallback(p, q, sp, sq, b, D, D_lo[0], D_hi[0], rng)

    def _thresholds(self, p, q, b):
        self.exact_solves += 1
        return GRAPHS(("thresholds", b), _solve(b), p, q).tolist()

    def _fallback(self, p, q, sp, sq, b, D, D1_lo, D1_hi, rng):
        """Draw from (p - D_1 q)_+ by rejection from the envelope (p - D_1^- q)_+."""
        p, q = p / sp, q / sq
        if D is None:
            envelope = (p - D1_lo * q).clamp_min(0.0)
            cdf = envelope.cumsum(0)
            for _ in range(MAX_PROPOSALS):
                y = torch.searchsorted(cdf, cdf[-1:] * float(rng.random()), right=True).clamp_max(cdf.numel() - 1)
                total, py, qy, g, token = torch.cat([cdf[-1:], p[y], q[y], envelope[y], y.double()]).tolist()
                if total <= 0:
                    break
                height = rng.random() * g
                if height < py - D1_hi * qy:
                    return int(token)
                if D is None:
                    D = self._thresholds(p, q, b)
                if height < py - D[0] * qy:
                    return int(token)
            if D is None:
                D = self._thresholds(p, q, b)
        rest = (p - D[0] * q).clamp_min(0.0)
        return sample(torch.where(rest.sum() > 0, rest, p), rng)

    def warmup(self, vocab, max_candidates, device):
        """Capture the CUDA graphs for up to max_candidates candidates."""
        p = torch.full((vocab,), 1.0 / vocab, dtype=torch.float64, device=device)
        for b in range(2, max_candidates + 1):
            GRAPHS(("buckets", b), bucket_pass, p, p, token_ids([0] * b, p.device))
            GRAPHS(("thresholds", b), _solve(b), p, p)
