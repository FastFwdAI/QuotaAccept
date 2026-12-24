"""Generate a reply with speculative decoding and print its speed and accept length."""
import argparse
import time

import torch

from quotaaccept import METHODS, AutoregressiveEngine, TreeEngine, make_verifier
from quotaaccept.models import encode, eos_ids, load_pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--method", default="quotaaccept", choices=["ar", *METHODS])
    parser.add_argument("--branching", type=int, nargs="+", default=[4, 2, 1, 1])
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    target, draft, tokenizer = load_pair(args.target, args.draft)
    prompt = encode(tokenizer, args.prompt)
    options = dict(temperature=args.temperature, eos_ids=eos_ids(target, tokenizer), seed=args.seed,
                   max_length=len(prompt) + args.max_new_tokens + 16)
    if args.method == "ar":
        engine = AutoregressiveEngine(target, **options)
    else:
        engine = TreeEngine(target, draft, make_verifier(args.method), args.branching, **options)

    engine.generate(prompt, args.max_new_tokens)        # first run captures the CUDA graphs
    engine.seed(args.seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    output, accepted = engine.generate(prompt, args.max_new_tokens)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    print(tokenizer.decode(output, skip_special_tokens=True))
    print(f"\n{len(output)} tokens, {len(output) / seconds:.2f} tok/s", end="")
    print(f", accept length {sum(accepted) / len(accepted):.2f}" if accepted else "")


if __name__ == "__main__":
    main()
