"""Exactness, optimality conditions and agreement of the two implementations on small vocabularies."""
import itertools
import math
import shutil

import numpy as np
import pytest
import torch

from quotaaccept import QuotaAccept, accept_probability, quota_accept, solve_thresholds
from quotaaccept import bounds
from quotaaccept.baselines import KSeq, SpecInfer
from quotaaccept.baselines.kseq import solve_scale
from quotaaccept.buckets import BUCKETS, bucket_pass


def random_laws(rng, n):
    p = rng.dirichlet(np.full(n, rng.choice([0.05, 0.3, 1.0])))
    q = p * np.exp(rng.normal(0, rng.choice([1e-6, 0.3, 2.0]), n))
    if n > 2 and rng.random() < 0.3:
        q[rng.integers(n)] = 0.0
    if n > 2 and rng.random() < 0.3:
        p[rng.integers(n)] = 0.0
    if p.sum() == 0 or q.sum() == 0:
        return random_laws(rng, n)
    return torch.tensor(p / p.sum()), torch.tensor(q / q.sum())


CASES = [([0.2, 0.8], [0.2, 0.8]), ([0.0, 1.0], [1.0, 0.0]), ([0.1, 0.2, 0.7], [0.6, 0.4, 0.0]),
         ([0.7, 0.25, 0.05], [0.3, 0.35, 0.35]), ([0.5, 0.5, 0.0], [1 / 3, 1 / 3, 1 / 3])]
CASES = [tuple(torch.tensor(v, dtype=torch.float64) for v in case) for case in CASES]
CASES += [random_laws(np.random.default_rng(i), 3) for i in range(12)]


def specinfer_acceptance(p, q, b):
    rest, missed = p, 1.0
    for _ in range(b):
        left = (rest - q).clamp_min(0)
        mass = float(left.sum())
        missed *= mass
        rest = left / mass if mass > 0 else rest
    return 1 - missed


@pytest.mark.parametrize("b", [1, 2, 3, 5])
def test_output_law_by_enumeration(b):
    for p, q in CASES:
        x, D = solve_thresholds(p, q, b)
        x, D = float(x), D.tolist()
        rest = (p - D[0] * q).clamp_min(0).numpy()
        law, fallback, tested = np.zeros(len(p)), 0.0, np.zeros(b)
        for candidates in itertools.product(range(len(p)), repeat=b):
            mass = math.prod(float(q[y]) for y in candidates)
            if mass == 0:
                continue
            for j, y in enumerate(candidates):
                tested[j] += mass
                a = accept_probability(float(p[y]), float(q[y]), D, j)
                law[y] += mass * a
                mass *= 1 - a
            fallback += mass
        if rest.sum() > 0:
            law += fallback * rest / rest.sum()
        np.testing.assert_allclose(law, p.numpy(), atol=1e-12)
        assert fallback == pytest.approx(x, abs=1e-12)
        np.testing.assert_allclose(tested, -np.diff(D), atol=1e-12)
        assert 1 - x >= specinfer_acceptance(p, q, b) - 1e-12


def test_thresholds_solve_the_defining_equations():
    rng = np.random.default_rng(1)
    for _ in range(40):
        p, q = random_laws(rng, int(rng.integers(2, 200)))
        b = int(rng.integers(2, 9))
        x, D = solve_thresholds(p, q, b)
        assert D[-1] == 0 and float(D[0] - D[1]) == pytest.approx(1, abs=1e-14)
        for j in range(b):
            phi = float((D[j] * q - p).clamp_min(0).sum())
            assert phi == pytest.approx(float(x + D[j + 1]), abs=1e-10)


def test_bounds_contain_the_thresholds():
    rng = np.random.default_rng(2)
    for _ in range(150):
        p, q = random_laws(rng, int(rng.integers(2, 300)))
        b = int(rng.integers(2, 9))
        x, D = solve_thresholds(p, q, b)
        out = bucket_pass(p, q, torch.zeros(b, dtype=torch.long)).numpy()
        args = (*out[:4 * BUCKETS].reshape(4, BUCKETS), b, bounds.rounding_margin(len(p), b))
        x_lo, x_hi, D_lo, D_hi = bounds.bounds_python(*args)
        assert x_lo <= x <= x_hi
        assert all(lo <= d <= hi for lo, d, hi in zip(D_lo, D.tolist(), D_hi))


@pytest.mark.skipif(not any(map(shutil.which, ("gcc", "clang", "cc"))), reason="requires a C compiler")
def test_c_bounds_match_python_bitwise():
    bounds._LIBRARY = bounds._load()
    rng = np.random.default_rng(5)
    for _ in range(300):
        p, q = random_laws(rng, int(rng.integers(2, 300)))
        b = int(rng.integers(2, 9))
        out = bucket_pass(p, q, torch.zeros(b, dtype=torch.long)).numpy()
        args = (*out[:4 * BUCKETS].reshape(4, BUCKETS), b, bounds.rounding_margin(len(p), b))
        assert bounds.bounds_c(*args) == bounds.bounds_python(*args)


def test_fast_verifier_accepts_the_same_tokens():
    rng = np.random.default_rng(3)
    fast = QuotaAccept()
    for _ in range(300):
        p, q = random_laws(rng, int(rng.integers(2, 300)))
        b = int(rng.integers(1, 7))
        candidates = rng.choice(len(q), size=b, p=(q / q.sum()).numpy()).tolist()
        if rng.random() < 0.3:
            candidates = candidates[:1] * b
        seed = int(rng.integers(1 << 62))
        j, y = quota_accept(p, q, candidates, np.random.default_rng(seed))
        k, z = fast(p, q, candidates, np.random.default_rng(seed))
        assert (j >= 0) == (k >= 0)
        if j >= 0:
            assert y == z
    assert fast.exact_solves < fast.nodes


def test_kseq_scale():
    for p, q in CASES[3:]:
        for b in (2, 4):
            rho, beta = map(float, solve_scale(p, q, b))
            assert 1 - (1 - beta) ** b == pytest.approx(rho * beta, abs=1e-9)
            accepted = 1 - (1 - beta) ** b
            assert accepted <= 1 - float(solve_thresholds(p, q, b)[0]) + 1e-9


@pytest.mark.parametrize("verifier", [QuotaAccept(), SpecInfer(), KSeq()], ids=lambda v: v.name)
@pytest.mark.parametrize("b", [1, 4])
def test_sampled_law(verifier, b, runs=6000):
    rng = np.random.default_rng(4)
    p = torch.tensor([0.35, 0.3, 0.2, 0.15, 0.0], dtype=torch.float64)
    q = torch.tensor([0.05, 0.25, 0.2, 0.3, 0.2], dtype=torch.float64)
    counts = np.zeros(len(p))
    for candidates in rng.choice(len(q), size=(runs, b), p=q.numpy()):
        counts[verifier(p, q, candidates.tolist(), rng)[1]] += 1
    assert counts[4] == 0
    expected = p.numpy()[:4] * runs
    assert ((counts[:4] - expected) ** 2 / expected).sum() < 16.3      # chi-square with 3 df, 0.1% level


def test_rejects_invalid_inputs():
    p = torch.full((4,), 0.25, dtype=torch.float64)
    with pytest.raises(TypeError):
        QuotaAccept()(p.float(), p.float(), [0, 1], np.random.default_rng(0))
    with pytest.raises(IndexError):
        QuotaAccept()(p, p, [0, 4], np.random.default_rng(0))
    q = torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=torch.float64)
    with pytest.raises(ValueError):
        QuotaAccept()(p, q, [0, 2], np.random.default_rng(0))
