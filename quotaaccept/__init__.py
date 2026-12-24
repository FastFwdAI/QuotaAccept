"""QuotaAccept: exact and optimal sequential verification for multi-candidate speculative decoding."""
from .engine import AutoregressiveEngine, TreeEngine
from .fast import QuotaAccept
from .rule import accept_probability, quota_accept, solve_thresholds
from .verifiers import METHODS, make_verifier

__all__ = ["QuotaAccept", "quota_accept", "solve_thresholds", "accept_probability",
           "TreeEngine", "AutoregressiveEngine", "make_verifier", "METHODS"]
