"""Intervals for x and the thresholds D_j from the bucket masses and ratio ranges.

bounds.c is compiled with the system C compiler on first use. Without a compiler the Python version below is used.
"""
import bisect
import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("bounds.c")
FLAGS = ["-O2", "-ffp-contract=off", "-shared", "-fPIC"]
TOLERANCE = 1e-16
MAX_STEPS = 200


def rounding_margin(vocab, b):
    """Outward widening of every interval; covers floating-point summation over the vocabulary."""
    return 1e-12 + 8.0 * vocab * 2.0 ** -53 * (b + 2)


# ---------------------------------------------------------------- Python version
def split_buckets(P, Q, lo, hi):
    """Upper pair: each bucket becomes two tokens at its smallest and largest ratio."""
    with np.errstate(invalid="ignore"):
        width = hi - lo
    two = (width > 0) & (Q > 0)
    with np.errstate(invalid="ignore", over="ignore"):
        qa = np.where(two, np.clip((hi * Q - P) / np.where(two, width, 1.0), 0.0, Q), Q)
        pa = np.where(two, lo * qa, P)
    qb = np.where(two, Q - qa, 0.0)
    pb = np.where(two, np.maximum(P - pa, 0.0), 0.0)
    return np.stack([pa, pb], 1).ravel(), np.stack([qa, qb], 1).ravel()


class _Curve:
    def __init__(self, p, q):
        support = q > 0
        if not support.any():
            raise ValueError("q has no mass")
        with np.errstate(over="ignore"):
            r = p[support] / q[support]
        order = np.argsort(r, kind="stable")
        r = r[order]
        pc = np.concatenate([[0.0], np.cumsum(p[support][order])])
        qc = np.concatenate([[0.0], np.cumsum(q[support][order])])
        with np.errstate(invalid="ignore"):
            step = np.where(np.isinf(r[1:]), math.inf, qc[1:-1] * (r[1:] - r[:-1]))
        phi = np.concatenate([[0.0], np.cumsum(step)])
        self.r, self.pc, self.qc, self.phi = r.tolist(), pc.tolist(), qc.tolist(), phi.tolist()

    def inverse(self, t):
        if not t > 0.0:
            return self.r[0], -1
        k = bisect.bisect_right(self.phi, t)
        return (t + self.pc[k]) / self.qc[k], k

    def gamma(self, x, b):
        D, pieces = [0.0], []
        for _ in range(b):
            d, k = self.inverse(x + D[-1])
            D.append(d)
            pieces.append(k)
        return D[-1] - D[-2] - 1.0, pieces

    def bracket_root(self, b):
        lo, hi = 0.0, 1.0
        glo, plo = self.gamma(lo, b)
        if glo >= 0.0:
            return 0.0, 0.0
        ghi, phi = self.gamma(hi, b)
        usable, interpolated = ghi >= 0.0, False
        for _ in range(MAX_STEPS):
            if not hi - lo > TOLERANCE:
                break
            linear = usable and not interpolated and plo == phi
            inside, moved = True, set()
            if linear:
                root = lo + (-glo / (ghi - glo)) * (hi - lo)
                w = 4e-17 + root * 4.440892098500626e-16
                points = [root - w, root + w]
            else:
                points = [0.5 * (lo + hi)]
                inside = lo < points[0] < hi
            interpolated = linear
            for x in points:
                if linear and not lo < x < hi:
                    continue
                g, pieces = self.gamma(x, b)
                if g >= 0.0:
                    hi, ghi, phi, usable = x, g, pieces, True
                    moved.add("hi")
                else:
                    lo, glo, plo = x, g, pieces
                    moved.add("lo")
            if (linear and len(moved) == 2) or not inside:
                break
        return lo, hi


def bounds_python(P, Q, lo, hi, b, margin):
    lower, upper = _Curve(P, Q), _Curve(*split_buckets(P, Q, lo, hi))
    x_lo = max(lower.bracket_root(b)[0] - margin, 0.0)
    x_hi = min(upper.bracket_root(b)[1] + margin, 1.0)
    D_lo, D_hi = [0.0] * (b + 1), [0.0] * (b + 1)
    for i in range(b - 1, 0, -1):
        arg = x_lo + D_lo[i + 1] - margin
        d = 0.0 if arg < 0.0 else upper.inverse(arg)[0]
        D_lo[i] = max(d - margin * (1.0 + d), 0.0)
        d = min(lower.inverse(x_hi + D_hi[i + 1] + margin)[0], float(b - i))
        D_hi[i] = d + margin * (1.0 + d)
    D_lo[0], D_hi[0] = D_lo[1] + 1.0, D_hi[1] + 1.0
    return x_lo, x_hi, D_lo, D_hi


# ---------------------------------------------------------------- C version
_LIBRARY = None


def _load():
    compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if compiler is None:
        raise RuntimeError("no C compiler found")
    tag = hashlib.sha1(SOURCE.read_bytes() + " ".join(FLAGS).encode()).hexdigest()[:16]
    folder = Path(os.environ.get("QUOTAACCEPT_CACHE", Path.home() / ".cache" / "quotaaccept"))
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"bounds_{tag}{'.dll' if sys.platform == 'win32' else '.so'}"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            built = Path(tmp) / target.name
            subprocess.run([compiler, *FLAGS, str(SOURCE), "-o", str(built), "-lm"], check=True, capture_output=True)
            os.replace(built, target)
    function = ctypes.CDLL(str(target)).quota_bounds
    function.restype = ctypes.c_int
    function.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_double, ctypes.c_void_p]
    return function


def bounds_c(P, Q, lo, hi, b, margin):
    arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in (P, Q, lo, hi)]
    out = np.empty(2 * b + 4)
    code = _LIBRARY(arrays[0].size, *(a.ctypes.data for a in arrays), b, margin, out.ctypes.data)
    if code:
        raise ValueError(f"quota_bounds failed with code {code}")
    out = out.tolist()
    return out[0], out[1], out[2:b + 3], out[b + 3:]


def threshold_bounds(P, Q, lo, hi, b, margin):
    """(x^-, x^+, D^-, D^+) for b >= 2 candidates; D^- and D^+ are lists of b + 1 floats ending in 0."""
    global _LIBRARY
    if _LIBRARY is None:
        try:
            _LIBRARY = _load()
        except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
            warnings.warn(f"using the Python threshold bounds ({error})", RuntimeWarning)
            _LIBRARY = False
    return (bounds_c if _LIBRARY else bounds_python)(P, Q, lo, hi, b, margin)
