"""Speculative decoding with a fixed draft tree and static KV caches.

Each round of TreeEngine
  1. drafts a tree with the given branching factors, sampling the children of every node i.i.d. from the draft law,
  2. runs the target model once on all root-to-leaf paths,
  3. walks down the tree, calling the node verifier on the children of the current node, and adds a bonus token from
     the target law if a leaf is reached,
  4. keeps the cache of the surviving path.

A tree with branching factors (4, 2, 1, 1) is stored as 8 rows of length 4. At level k, consecutive blocks of rows
share one drafted token. Equal tokens in different blocks remain separate candidates.
"""
import math

import numpy as np
import torch
from transformers import StaticCache

from .graphs import GraphCache
from .rule import sample


def token_law(logits, vocab, temperature):
    return torch.softmax(logits[..., :vocab].double() / temperature, dim=-1)


class CachedModel:
    """A causal language model with a static KV cache of fixed length."""

    def __init__(self, model, rows, max_length):
        self.model = model
        self.device, dtype = model.device, model.dtype
        self.cache = self._new_cache(rows, max_length, dtype)
        self.prefill_cache = self.cache if rows == 1 else self._new_cache(1, max_length, dtype)
        future = torch.ones(max_length, max_length, dtype=torch.bool, device=self.device).triu(1)
        self.mask = torch.zeros(max_length, max_length, dtype=dtype, device=self.device)
        self.mask.masked_fill_(future, torch.finfo(dtype).min)
        self.graphs = GraphCache()

    def _new_cache(self, rows, max_length, dtype):
        return StaticCache(config=self.model.config, max_batch_size=rows, max_cache_len=max_length,
                           device=self.device, dtype=dtype)

    def _forward(self, ids, positions, cache):
        rows = ids.shape[0]
        return self.model(input_ids=ids, attention_mask=self.mask[positions][None, None].expand(rows, 1, -1, -1),
                          position_ids=positions[None].expand(rows, -1), cache_position=positions,
                          past_key_values=cache, use_cache=True).logits

    @torch.no_grad()
    def __call__(self, ids, start):
        """Logits of ids placed at positions start, start + 1, ..."""
        positions = torch.arange(start, start + ids.shape[1], device=self.device)
        return self.graphs("forward", lambda x, pos: self._forward(x, pos, self.cache), ids, positions)

    @torch.no_grad()
    def prefill(self, ids):
        """Run the prompt as one row and copy its cache to every row."""
        n = len(ids)
        logits = self._forward(torch.tensor([ids], device=self.device), torch.arange(n, device=self.device),
                               self.prefill_cache)
        if self.prefill_cache is not self.cache:
            for full, one in zip(self._tensors(self.cache), self._tensors(self.prefill_cache)):
                full[:, :, :n] = one[:, :, :n]
        return logits[0, -1]

    def keep_row(self, row, start, stop):
        """Copy positions [start, stop) of one row to every row."""
        if stop > start:
            for x in self._tensors(self.cache):
                x[:, :, start:stop] = x[row:row + 1, :, start:stop].clone()

    @staticmethod
    def _tensors(cache):
        return list(cache.key_cache) + list(cache.value_cache)


class _Engine:
    def __init__(self, vocab, temperature, max_length, eos_ids, seed, device):
        self.vocab, self.temperature, self.max_length = vocab, temperature, max_length
        self.eos_ids = set(eos_ids)
        self.device = device
        self.seed(seed)

    def seed(self, seed):
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.rng = np.random.default_rng(seed)

    def _check_length(self, prompt_ids, max_new_tokens, extra):
        if not prompt_ids:
            raise ValueError("empty prompt")
        if len(prompt_ids) + max_new_tokens + extra > self.max_length:
            raise ValueError("prompt and output exceed max_length")


class TreeEngine(_Engine):
    def __init__(self, target, draft, verifier, branching=(4, 2, 1, 1), temperature=1.0, max_length=2048, eos_ids=(),
                 seed=0):
        vocab = min(m.get_output_embeddings().weight.shape[0] for m in (target, draft))
        super().__init__(vocab, temperature, max_length, eos_ids, seed, target.device)
        self.verifier = verifier
        self.depth = len(branching)
        self.rows = math.prod(branching)
        self.blocks = [self.rows // math.prod(branching[:k + 1]) for k in range(self.depth)]
        self.block_start = [torch.arange(self.rows, device=self.device) // g * g for g in self.blocks]
        self.target = CachedModel(target, self.rows, max_length)
        self.draft = CachedModel(draft, self.rows, max_length)

    def _draft_tree(self, pending, start):
        """Tokens [rows, depth] and draft laws [rows, depth, vocab]."""
        tokens = torch.empty((self.rows, self.depth), dtype=torch.long, device=self.device)
        laws = torch.empty((self.rows, self.depth, self.vocab), dtype=torch.float64, device=self.device)
        ids = torch.tensor([pending] * self.rows, device=self.device)
        for k, block in enumerate(self.blocks):
            laws[:, k] = token_law(self.draft(ids, start)[:, -1], self.vocab, self.temperature)
            start += ids.shape[1]
            if k == 0:
                drawn = torch.multinomial(laws[0, 0], self.rows // block, replacement=True, generator=self.generator)
                tokens[:, 0] = drawn.repeat_interleave(block)
            else:
                drawn = torch.multinomial(laws[:, k], 1, generator=self.generator).squeeze(1)
                tokens[:, k] = drawn[self.block_start[k]]
            ids = tokens[:, k:k + 1]
        return tokens, laws

    def _verify_tree(self, tokens, q, p):
        """Output tokens of the round, number of accepted draft tokens and a surviving row."""
        rows, output = list(range(self.rows)), []
        for k, block in enumerate(self.blocks):
            candidates = [tokens[r][k] for r in rows if r % block == 0]
            j, y = self.verifier(p[rows[0], k], q[rows[0], k], candidates, self.rng)
            output.append(y)
            if j < 0:
                return output, k, rows[0]
            rows = [r for r in rows if tokens[r][k] == y]
            if y in self.eos_ids:
                return output, k + 1, rows[0]
        output.append(sample(p[rows[0], self.depth], self.rng))
        return output, self.depth, rows[0]

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens):
        """Returns the new tokens and the number of accepted draft tokens in each round."""
        prompt_ids = list(prompt_ids)
        self._check_length(prompt_ids, max_new_tokens, self.depth + 1)
        if len(prompt_ids) > 1:
            self.target.prefill(prompt_ids[:-1])
            self.draft.prefill(prompt_ids[:-1])
        target_length = draft_length = len(prompt_ids) - 1
        last, pending = prompt_ids[-1], prompt_ids[-1:]      # pending: tokens missing from the draft cache
        output, accepted = [], []
        while True:
            tokens, q = self._draft_tree(pending, draft_length)
            root = torch.full((self.rows, 1), last, device=self.device)
            p = token_law(self.target(torch.cat([root, tokens], 1), target_length), self.vocab, self.temperature)
            tokens = tokens.tolist()
            new, m, row = self._verify_tree(tokens, q, p)
            output += new
            accepted.append(m)
            if len(output) >= max_new_tokens or new[-1] in self.eos_ids:
                return output[:max_new_tokens], accepted
            target_stop = target_length + 1 + m
            draft_stop = draft_length + len(pending) + min(m, self.depth - 1)
            self.target.keep_row(row, target_length, target_stop)
            self.draft.keep_row(row, draft_length, draft_stop)
            target_length, draft_length = target_stop, draft_stop
            last = new[-1]
            pending = [tokens[row][-1], last] if m == self.depth else [last]


class AutoregressiveEngine(_Engine):
    """Sampling from the target model alone."""

    def __init__(self, target, temperature=1.0, max_length=2048, eos_ids=(), seed=0, vocab=None):
        vocab = vocab or target.get_output_embeddings().weight.shape[0]
        super().__init__(vocab, temperature, max_length, eos_ids, seed, target.device)
        self.target = CachedModel(target, 1, max_length)

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens):
        prompt_ids = list(prompt_ids)
        self._check_length(prompt_ids, max_new_tokens, 0)
        logits = self.target.prefill(prompt_ids)
        output = []
        while True:
            law = token_law(logits, self.vocab, self.temperature)
            y = int(torch.multinomial(law, 1, generator=self.generator))
            output.append(y)
            if len(output) >= max_new_tokens or y in self.eos_ids:
                return output, []
            logits = self.target(torch.tensor([[y]], device=self.device), len(prompt_ids) + len(output) - 1)[0, -1]
