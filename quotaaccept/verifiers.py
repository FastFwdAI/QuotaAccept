from .baselines import ISLP, KSeq, SpecInfer
from .fast import QuotaAccept

METHODS = {cls.name: cls for cls in (QuotaAccept, SpecInfer, KSeq, ISLP)}


def make_verifier(name):
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}; choose from {', '.join(METHODS)}")
    return METHODS[name]()
