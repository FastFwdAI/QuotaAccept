"""Throughput and accept length on SpecBench (first-turn prompts)."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from quotaaccept import METHODS, AutoregressiveEngine, TreeEngine, make_verifier
from quotaaccept.models import encode, load_pair

WARMUP = ["Explain why the sky is blue.", "Write a short story about a lighthouse keeper."]


def seed_of(*key):
    return int(hashlib.sha256(json.dumps(key).encode()).hexdigest()[:15], 16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--questions", required=True, help="question.jsonl of Spec-Bench")
    parser.add_argument("--methods", nargs="+", default=["ar", *METHODS], choices=["ar", *METHODS])
    parser.add_argument("--branching", type=int, nargs="+", default=[4, 2, 1, 1])
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    target, draft, tokenizer = load_pair(args.target, args.draft)
    questions = [json.loads(line) for line in open(args.questions, encoding="utf-8") if line.strip()][:args.limit]
    prompts = {q["question_id"]: encode(tokenizer, q["turns"][0]) for q in questions}
    warmup = [encode(tokenizer, text) for text in WARMUP]
    longest = max(map(len, [*prompts.values(), *warmup]))
    max_length = (longest + args.max_new_tokens + 16 + 7) // 8 * 8

    # Every method generates exactly max_new_tokens tokens, so no EOS ids are passed.
    options = dict(temperature=args.temperature, max_length=max_length)
    tree = TreeEngine(target, draft, None, args.branching, **options)
    ar = AutoregressiveEngine(target, vocab=tree.vocab, **options)
    verifiers = {m: make_verifier(m) for m in args.methods if m != "ar"}
    for verifier in verifiers.values():
        verifier.warmup(tree.vocab, max(tree.rows, 2), target.device)

    def run(method, prompt, seed):
        engine = ar if method == "ar" else tree
        if method != "ar":
            tree.verifier = verifiers[method]
        engine.seed(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        tokens, accepted = engine.generate(prompt, args.max_new_tokens)
        torch.cuda.synchronize()
        return dict(seconds=time.perf_counter() - start, tokens=len(tokens), accepted=accepted)

    for prompt in warmup:
        for method in args.methods:
            run(method, prompt, args.seed)
    for n in (1, 2):                                     # both call shapes of the draft model
        tree.draft(torch.ones((tree.rows, n), dtype=torch.long, device=tree.device), 0)

    records = {method: [] for method in args.methods}
    for i, (question_id, prompt) in enumerate(prompts.items()):
        order = list(args.methods)
        random.Random(seed_of(args.seed, i)).shuffle(order)
        for method in order:
            records[method].append(dict(id=question_id, **run(method, prompt, seed_of(args.seed, question_id))))
        if (i + 1) % 40 == 0:
            print(f"{i + 1}/{len(prompts)} prompts", flush=True)

    summary = {}
    for method, rows in records.items():
        accepted = [m for row in rows for m in row["accepted"]]
        summary[method] = dict(tokens_per_second=sum(r["tokens"] for r in rows) / sum(r["seconds"] for r in rows),
                               accept_length=sum(accepted) / len(accepted) if accepted else None)
    base = summary.get("ar", {}).get("tokens_per_second")
    print(f"\n{'method':<14}{'tok/s':>8}{'x AR':>8}{'accept length':>16}")
    for method, row in summary.items():
        speedup = f"{row['tokens_per_second'] / base:.2f}" if base else "-"
        length = f"{row['accept_length']:.2f}" if row["accept_length"] is not None else "-"
        print(f"{method:<14}{row['tokens_per_second']:>8.2f}{speedup:>8}{length:>16}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(args=vars(args) | {"out": str(args.out)}, summary=summary, records=records),
                                       indent=1))


if __name__ == "__main__":
    main()
