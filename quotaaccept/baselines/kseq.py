"""K-SEQ (Sun et al., 2023) with the optimal scale.

Every check accepts y with probability min{1, p(y) / (rho q(y))}, where rho in [1, b] solves

    1 - (1 - beta)^b = rho beta,    beta(rho) = sum_y min{p(y) / rho, q(y)}.

The fallback law is proportional to p - sum_{i<b} (1 - beta)^i min{p / rho, q}.
"""
import torch

from ..fast import check_inputs, single_step, token_ids
from ..graphs import GRAPHS
from ..rule import sample


def solve_scale(p, q, b, iterations=45):
    """(rho, beta) by bisection."""
    lo, hi = p.new_ones(()), p.new_full((), float(b))
    for _ in range(iterations):
        rho = (lo + hi) * 0.5
        beta = torch.minimum(p / rho, q).sum()
        tail = (p - rho * q).clamp_min(0.0).sum()
        small = beta.clamp_max(0.25)
        # Compare 1 - (1 - beta)^b with rho beta without cancellation for small and for large beta.
        below = torch.where(beta < 0.25, -torch.expm1(b * torch.log1p(-small)) > rho * small,
                            tail > (1.0 - beta).clamp_min(0.0).pow(b))
        lo, hi = torch.where(below, rho, lo), torch.where(below, hi, rho)
    return hi, torch.minimum(p / hi, q).sum()


def _plan(b):
    def plan(p, q, ids):
        if p.is_cuda:
            from .kseq_kernels import solve_scale_sorted
            rho, beta = solve_scale_sorted(p, q, b).unbind()
        else:
            rho, beta = solve_scale(p, q, b)
        return torch.cat([(p[ids] / (rho * q[ids])).clamp_max(1.0), rho[None], beta[None]])
    return plan


class KSeq:
    name = "kseq"

    def __call__(self, p, q, candidates, rng):
        candidates = check_inputs(p, q, candidates)
        b = len(candidates)
        if b == 1:
            return single_step(p, q, candidates[0], rng)
        *accept, rho, beta = GRAPHS(("kseq", b), _plan(b), p, q, token_ids(candidates, p.device)).tolist()
        for j, y in enumerate(candidates):
            if rng.random() < accept[j]:
                return j, y
        scale = sum((1.0 - beta) ** i for i in range(b))
        rest = (p - scale * torch.minimum(p / rho, q)).clamp_min(0.0)
        return -1, sample(torch.where(rest.sum() > 0, rest, p), rng)

    def warmup(self, vocab, max_candidates, device):
        p = torch.full((vocab,), 1.0 / vocab, dtype=torch.float64, device=device)
        for b in range(2, max_candidates + 1):
            GRAPHS(("kseq", b), _plan(b), p, p, token_ids([0] * b, p.device))
