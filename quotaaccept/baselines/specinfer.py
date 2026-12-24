"""SpecInfer (Miao et al., 2024): recursive rejection sampling."""
import torch

from ..fast import check_inputs
from ..rule import sample


class SpecInfer:
    name = "specinfer"

    def __call__(self, p, q, candidates, rng):
        candidates = check_inputs(p, q, candidates)
        rest = p
        for j, y in enumerate(candidates):
            py, qy = torch.stack([rest[y], q[y]]).tolist()
            if rng.random() * qy < py:
                return j, y
            left = (rest - q).clamp_min(0.0)
            total = left.sum()
            rest = torch.where(total > 0, left / total, rest)
        return -1, sample(rest, rng)

    def warmup(self, vocab, max_candidates, device):
        pass
