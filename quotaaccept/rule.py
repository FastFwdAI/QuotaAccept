"""The QuotaAccept rule at one node (Algorithm 1).

p is the target law, q the draft law, and X_1, ..., X_b are drawn i.i.d. from q. With r = p / q and

    phi(D) = sum_y (D q(y) - p(y))_+ ,

the thresholds solve phi(D_j) = x + D_{j+1}, D_{b+1} = 0, D_1 - D_2 = 1. Check j accepts X_j = y with probability
min{1, (r(y) - D_{j+1})_+ / (D_j - D_{j+1})}. If every check rejects, the token is drawn from (p - D_1 q)_+.
The output has law p and a candidate is accepted with probability 1 - x.
"""
import math

import torch

GEOMETRIC_DENSITY = 64      # first bracket of x: the grid 2^(-i/64)
REFINE_POINTS = 65535       # each refinement divides the bracket by 2^16
REFINE_ROUNDS = 3

_CONSTANTS = {}


def _constant(name, device, make):
    key = (name, str(device))
    if key not in _CONSTANTS:
        _CONSTANTS[key] = make().to(device)
    return _CONSTANTS[key]


def _geometric_grid(device):
    def make():
        n = 1074 * GEOMETRIC_DENSITY
        return torch.tensor([0.0] + [2.0 ** (-i / GEOMETRIC_DENSITY) for i in range(n, -1, -1)], dtype=torch.float64)
    return _constant("geometric", device, make)


def _unit_steps(device):
    return _constant("steps", device,
                     lambda: torch.arange(1, REFINE_POINTS + 1, dtype=torch.float64) / (REFINE_POINTS + 1))


class QuotaCurve:
    """phi, its inverse and the leftover mass sum_y (p - D q)_+, from sorted ratios and prefix sums."""

    def __init__(self, p, q):
        support = q > 0
        zero = torch.zeros_like(p)
        ratio = torch.where(support, p / torch.where(support, q, torch.ones_like(q)), torch.full_like(p, math.inf))
        self.ratio, order = torch.sort(ratio, stable=True)
        ps = torch.where(support, p, zero)[order]
        qs = q[order]
        pad = zero[:1]
        self.p_below = torch.cat([pad, ps.cumsum(0)])
        self.q_below = torch.cat([pad, qs.cumsum(0)])
        self.p_above = torch.cat([ps.flip(0).cumsum(0).flip(0), pad])
        self.q_above = torch.cat([qs.flip(0).cumsum(0).flip(0), pad])
        self.p_outside = torch.where(support, zero, p).sum()
        nxt = self.ratio[1:]
        step = torch.where(torch.isinf(nxt), torch.full_like(nxt, math.inf),
                           self.q_below[1:-1] * (nxt - self.ratio[:-1]))
        self.phi_at_ratio = torch.cat([pad, step.cumsum(0)])

    def inverse(self, t):
        """max{D : phi(D) <= t} and the index of the linear piece."""
        k = torch.searchsorted(self.phi_at_ratio, t, right=True)
        return (t + self.p_below[k]) / self.q_below[k], k

    def leftover(self, D):
        k = torch.searchsorted(self.ratio, D, right=True)
        return self.p_outside + (self.p_above[k] - D * self.q_above[k]).clamp_min(0.0), k

    def gap(self, x, b):
        """x - sum_y (p - D_1(x) q)_+, which is increasing in x with root x_QA, and the pieces used."""
        D, pieces = torch.zeros_like(x), []
        for _ in range(b):
            D, k = self.inverse(x + D)
            pieces.append(k)
        rest, k = self.leftover(D)
        return x - rest, torch.stack(pieces + [k], -1)


def _bracket(x, gap, pieces):
    index = _constant(("range", x.numel()), x.device, lambda: torch.arange(x.numel()))
    first = torch.where((gap >= 0) & (index >= 1), index, x.numel() - 1).amin().reshape(1)
    ends = torch.cat([first - 1, first])
    return x[ends], gap[ends], pieces[ends]


def solve_thresholds(p, q, b):
    """Fallback probability x and thresholds [D_1, ..., D_b, 0] of normalized float64 vectors p, q.

    Fixed shapes and no host synchronization, so the solve can be captured in a CUDA graph.
    """
    if b < 1:
        raise ValueError("at least one candidate is required")
    if b == 1:
        x = (p - q).clamp_min(0.0).sum()
        return x, torch.stack([torch.ones_like(x), torch.zeros_like(x)])

    curve = QuotaCurve(p, q)
    grid = _geometric_grid(p.device)
    gap, pieces = curve.gap(grid, b)
    gap0 = gap[0]
    ends, gaps, pieces = _bracket(grid, gap, pieces)
    steps = _unit_steps(p.device)
    for _ in range(REFINE_ROUNDS):
        grid = torch.cat([ends[:1], ends[:1] + (ends[1:] - ends[:1]) * steps, ends[1:]])
        ends, gaps, pieces = _bracket(grid, *curve.gap(grid, b))

    # Both ends on one linear piece: interpolate. Otherwise the bracket is already one ulp wide.
    lo, hi = ends.unbind()
    rise = gaps[1] - gaps[0]
    root = lo - gaps[0] / torch.where(rise > 0, rise, torch.ones_like(rise)) * (hi - lo)
    root = torch.minimum(torch.maximum(torch.where(rise > 0, root, lo), lo), hi)
    x = torch.where((pieces[0] == pieces[1]).all(), root, hi)
    x = torch.where(gap0 >= 0, torch.zeros_like(x), x)
    x = torch.where(curve.p_below[-1] <= 0, torch.ones_like(x), x)

    x1 = x.reshape(1)
    D = [torch.zeros_like(x1)]
    for _ in range(b - 1):
        D.append(curve.inverse(x1 + D[-1])[0])
    D.append(D[-1] + 1.0)
    return x, torch.cat(D[::-1])


def accept_probability(py, qy, D, j):
    """Probability that check j (0-based) accepts a token with target mass py and draft mass qy."""
    width = (D[j] - D[j + 1]) * qy
    if width <= 0.0:
        return 0.0
    return min(max((min(py, D[j] * qy) - min(py, D[j + 1] * qy)) / width, 0.0), 1.0)


def sample(weights, rng):
    """Draw an index with probability proportional to the weights, using one uniform."""
    cdf = weights.cumsum(0)
    index = torch.searchsorted(cdf, cdf[-1:] * float(rng.random()), right=True)
    return int(index.clamp_max(cdf.numel() - 1))


def quota_accept(p, q, candidates, rng):
    """Algorithm 1. Returns (j, token), where j is the accepted position or -1 for a fallback token."""
    p, q = p / p.sum(), q / q.sum()
    _, D = solve_thresholds(p, q, len(candidates))
    D = D.tolist()
    for j, y in enumerate(candidates):
        if rng.random() < accept_probability(float(p[y]), float(q[y]), D, j):
            return j, int(y)
    rest = (p - D[0] * q).clamp_min(0.0)
    return -1, sample(rest if float(rest.sum()) > 0 else p, rng)
