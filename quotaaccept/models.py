import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_pair(target, draft, device="cuda", dtype=torch.bfloat16):
    """Target model, draft model and the shared tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(target)
    other = AutoTokenizer.from_pretrained(draft).get_vocab()
    shared = min(len(tokenizer), len(other))
    if any(i < shared and other.get(token) != i for token, i in tokenizer.get_vocab().items()):
        raise ValueError("the two models use different tokenizers")

    def load(name):
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation="sdpa").to(device).eval()

    return load(target), load(draft), tokenizer


def encode(tokenizer, prompt):
    """Chat template if the tokenizer has one, otherwise the plain prompt."""
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                             return_dict=False)
    return tokenizer(prompt)["input_ids"]


def eos_ids(model, tokenizer):
    ids = model.generation_config.eos_token_id
    ids = ids if isinstance(ids, (list, tuple)) else [ids]
    return {i for i in [*ids, tokenizer.eos_token_id] if i is not None}
