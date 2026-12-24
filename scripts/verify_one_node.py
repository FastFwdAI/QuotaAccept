"""QuotaAccept at one node with a small vocabulary: thresholds, acceptance probability and output law."""
import numpy as np
import torch

from quotaaccept import QuotaAccept, solve_thresholds

p = torch.tensor([0.40, 0.30, 0.20, 0.10], dtype=torch.float64)
q = torch.tensor([0.10, 0.25, 0.25, 0.40], dtype=torch.float64)
b, runs = 3, 20000

x, D = solve_thresholds(p, q, b)
print(f"thresholds D_1..D_{b}:", [round(d, 4) for d in D.tolist()[:-1]])
print(f"acceptance probability: {1 - float(x):.4f}")

rng = np.random.default_rng(0)
verifier = QuotaAccept()
counts, accepted = np.zeros(len(p)), 0
for _ in range(runs):
    candidates = rng.choice(len(q), size=b, p=q.numpy()).tolist()
    j, y = verifier(p, q, candidates, rng)
    counts[y] += 1
    accepted += j >= 0
print(f"measured over {runs} runs: accepted {accepted / runs:.4f}, output law {np.round(counts / runs, 3).tolist()}")
