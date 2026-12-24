"""GPU kernels against their CPU counterparts."""
import numpy as np
import pytest
import torch

from quotaaccept import QuotaAccept, quota_accept, solve_thresholds
from quotaaccept.buckets import BUCKETS, bucket_pass
from quotaaccept.baselines import ISLP, KSeq, SpecInfer
from quotaaccept.baselines.kseq import solve_scale

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def laws(vocab, seed):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(vocab, generator=g, dtype=torch.float64) * 4
    noise = torch.randn(vocab, generator=g, dtype=torch.float64)
    return torch.softmax(logits, 0), torch.softmax(logits + noise, 0)


@pytest.mark.parametrize("vocab", [1000, 128256])
def test_buckets_and_thresholds(vocab):
    p, q = laws(vocab, 0)
    for b in (2, 4, 8):
        ids = torch.arange(b)
        cpu, gpu = bucket_pass(p, q, ids), bucket_pass(p.cuda(), q.cuda(), ids.cuda()).cpu()
        for part in (0, 1):                                   # total mass on each side of the fixed buckets
            s = slice(part * BUCKETS, (part + 1) * BUCKETS)
            assert torch.allclose(cpu[s].sum(), gpu[s].sum())
            assert (cpu[s] - gpu[s]).abs().sum() < 1e-3        # float32 log2 may move tokens at bucket edges
        assert torch.allclose(cpu[4 * BUCKETS:], gpu[4 * BUCKETS:], rtol=1e-12)
        x, D = solve_thresholds(p, q, b)
        x_gpu, D_gpu = solve_thresholds(p.cuda(), q.cuda(), b)
        assert torch.allclose(D, D_gpu.cpu(), atol=1e-10) and abs(float(x - x_gpu.cpu())) < 1e-10


def test_fast_verifier_matches_the_rule():
    rng = np.random.default_rng(0)
    fast = QuotaAccept()
    for seed in range(4):
        p, q = laws(32000, seed)
        pg, qg = p.cuda(), q.cuda()
        for _ in range(40):
            b = int(rng.integers(1, 9))
            candidates = rng.choice(len(q), size=b, p=(q / q.sum()).numpy()).tolist()
            s = int(rng.integers(1 << 62))
            j, y = quota_accept(pg, qg, candidates, np.random.default_rng(s))
            k, z = fast(pg, qg, candidates, np.random.default_rng(s))
            assert (j >= 0) == (k >= 0) and (j < 0 or y == z)


def test_kseq_scale():
    from quotaaccept.baselines.kseq_kernels import solve_scale_sorted
    for seed in range(3):
        p, q = laws(32000, seed)
        for b in (2, 4, 8):
            rho, beta = solve_scale(p, q, b)
            found = solve_scale_sorted(p.cuda(), q.cuda(), b).cpu()
            assert torch.allclose(found, torch.stack([rho, beta]), rtol=1e-9)


@pytest.mark.parametrize("cls", [QuotaAccept, SpecInfer, KSeq, ISLP])
def test_sampled_law(cls, runs=4000):
    rng = np.random.default_rng(1)
    p, q = laws(50, 2)
    pg, qg, verifier = p.cuda(), q.cuda(), cls()
    counts = np.zeros(len(p))
    for candidates in rng.choice(len(q), size=(runs, 4), p=(q / q.sum()).numpy()):
        counts[verifier(pg, qg, candidates.tolist(), rng)[1]] += 1
    expected = p.numpy() * runs
    keep = expected >= 5
    observed, expected = (np.append(a[keep], a[~keep].sum()) for a in (counts, expected))
    df = len(expected) - 1
    assert (((observed - expected) ** 2 / expected).sum() - df) / np.sqrt(2 * df) < 4
