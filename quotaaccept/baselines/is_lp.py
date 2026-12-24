"""IS-LP (Khisti et al., 2025): importance sampling with a truncated linear program.

A tournament of pairwise comparisons selects one candidate. Comparisons among the five tokens ranked first use the
weights of the linear program, solved as a maximum flow in is_lp_head.cu; elsewhere the higher-ranked token wins. The
winner, with law r, is accepted with probability min{1, p / r}; otherwise the token is drawn from (p - r)_+.
"""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch

from ..fast import check_inputs, single_step
from ..graphs import GRAPHS
from ..rule import sample

HEAD = 5
Pointer = ctypes.c_void_p


def _check(code):
    if code:
        raise RuntimeError(f"CUDA/NVRTC error {code}")


@lru_cache(None)
def _kernel(device):
    nvrtc = ctypes.CDLL("libnvrtc.so.12")
    driver = ctypes.CDLL("libcuda.so.1")
    major, minor = torch.cuda.get_device_capability(device)
    source = Path(__file__).with_name("is_lp_head.cu").read_bytes()
    program = Pointer()
    _check(nvrtc.nvrtcCreateProgram(ctypes.byref(program), source, b"is_lp_head.cu", 0, None, None))
    try:
        options = (ctypes.c_char_p * 2)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--fmad=false")
        size = ctypes.c_size_t()
        if nvrtc.nvrtcCompileProgram(program, len(options), options):
            _check(nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size)))
            log = ctypes.create_string_buffer(size.value)
            _check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.value.decode())
        _check(nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size)))
        ptx = ctypes.create_string_buffer(size.value)
        _check(nvrtc.nvrtcGetPTX(program, ptx))
        module, function = Pointer(), Pointer()
        _check(driver.cuModuleLoadData(ctypes.byref(module), ptx))
        _check(driver.cuModuleGetFunction(ctypes.byref(function), module, b"solve_head"))
        return driver, module, function
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))


def head_weights(p, a, c):
    """Winning probabilities among the head tokens for two contestants with laws a and c."""
    s = p.numel()
    p, a, c = p.contiguous(), a.contiguous(), c.contiguous()
    weights = p.new_empty((s, s))
    with torch.cuda.device(p.device):
        driver, _, function = _kernel(p.device)
        values = [Pointer(x.data_ptr()) for x in (p, a, c, weights)] + [ctypes.c_int(s)]
        arguments = (Pointer * len(values))(*(ctypes.addressof(v) for v in values))
        stream = Pointer(torch.cuda.current_stream(p.device).cuda_stream)
        _check(driver.cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, stream, arguments, None))
    return weights


def split(b):
    left = 1 << ((b - 1).bit_length() - 1)
    return left, b - left


class Comparison:
    def __init__(self, p, a, c):
        self.order = torch.argsort(p - a * c, descending=True, stable=True)
        self.rank = torch.empty_like(self.order).scatter_(0, self.order, torch.arange(p.numel(), device=p.device))
        head = self.order[:HEAD]
        self.weights = head_weights(p[head], a[head], c[head])

    def win(self, other):
        """Probability that each token beats an opponent drawn from the given law."""
        a = other[self.order]
        s = self.weights.shape[0]
        out = a.flip(0).cumsum(0).flip(0) - 0.5 * a
        out[:s] = (self.weights * a[:s]).sum(1) + a[s:].sum()
        return out[self.rank]

    def left_wins(self, tokens, left, right):
        i, j = self.rank[tokens[torch.stack((left, right))]].unbind()
        s = self.weights.shape[0]
        weight = self.weights.flatten()[(s * i + j).clamp_max(s * s - 1).reshape(1)][0]
        return torch.where(torch.maximum(i, j) < s, weight, (i < j).double() + 0.5 * (i == j).double())


class Tournament:
    def __init__(self, p, q):
        self.p = p
        self.laws = {1: q}
        self.comparisons = {}

    def law(self, b):
        if b not in self.laws:
            left, right = split(b)
            a, c = self.law(left), self.law(right)
            match = self.comparisons[b] = Comparison(self.p, a, c)
            self.laws[b] = 2 * a * match.win(a) if left == right else a * match.win(c) + c * match.win(a)
        return self.laws[b]

    def winner(self, tokens, uniforms):
        positions = torch.arange(tokens.numel(), device=tokens.device)

        def play(start, n, used):
            if n == 1:
                return positions[start]
            left, right = split(n)
            i = play(start, left, used)
            j = play(start + left, right, used + left - 1)
            return torch.where(uniforms[used + n - 2] < self.comparisons[n].left_wins(tokens, i, j), i, j)

        return play(0, tokens.numel(), 0)


def _select(p, q, draws):
    p, q = p / p.sum(), q / q.sum()
    tokens, uniforms = draws[0].long(), draws[1]
    b = tokens.numel()
    tournament = Tournament(p, q)
    law = tournament.law(b)
    j = tournament.winner(tokens, uniforms)
    y = tokens[j.reshape(1)]
    accepted = uniforms[b - 1] * law[y] < p[y]
    return torch.where(accepted, j, -1), (p - law).clamp_min(0.0)


class ISLP:
    name = "is-lp"

    def __call__(self, p, q, candidates, rng):
        candidates = check_inputs(p, q, candidates)
        if not p.is_cuda:
            raise RuntimeError("IS-LP requires a CUDA device")
        b = len(candidates)
        if b == 1:
            return single_step(p, q, candidates[0], rng)
        draws = torch.tensor([candidates, rng.random(b).tolist()], dtype=torch.float64).to(p.device)
        j, rest = GRAPHS(("is-lp", b), _select, p, q, draws)
        j = int(j)
        if j >= 0:
            return j, candidates[j]
        return -1, sample(rest, rng)

    def warmup(self, vocab, max_candidates, device):
        p = torch.full((vocab,), 1.0 / vocab, dtype=torch.float64, device=device)
        for b in range(2, max_candidates + 1):
            GRAPHS(("is-lp", b), _select, p, p, p.new_zeros((2, b)))
