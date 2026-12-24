"""The tree engine on tiny random models."""
import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, OPTConfig, OPTForCausalLM

from quotaaccept import AutoregressiveEngine, TreeEngine, make_verifier

VOCAB = 7
PROMPT = [1, 4, 2]


def tiny(family, seed, hidden=16):
    torch.manual_seed(seed)
    if family == "llama":
        config = LlamaConfig(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, max_position_embeddings=64)
        model = LlamaForCausalLM(config)
    else:
        config = OPTConfig(vocab_size=VOCAB, hidden_size=hidden, ffn_dim=32, num_hidden_layers=1,
                           num_attention_heads=2, max_position_embeddings=64, word_embed_proj_dim=hidden)
        model = OPTForCausalLM(config)
    model.get_output_embeddings().weight.data.normal_(0, 1.0)
    return model.double().eval()


@torch.no_grad()
def two_token_law(model, prompt):
    first = torch.softmax(model(torch.tensor([prompt])).logits[0, -1], -1)
    rows = torch.tensor([prompt + [y] for y in range(VOCAB)])
    return (first[:, None] * torch.softmax(model(rows).logits[:, -1], -1)).numpy()


@pytest.mark.parametrize("family", ["llama", "opt"])
@pytest.mark.parametrize("method", ["quotaaccept", "specinfer", "ar"])
def test_engine_samples_from_the_target(family, method, runs=1200):
    target, draft = tiny(family, 0), tiny(family, 1)
    if method == "ar":
        engine = AutoregressiveEngine(target, max_length=32)
    else:
        engine = TreeEngine(target, draft, make_verifier(method), branching=(2, 2, 1), max_length=32)
    # Tokens 4 and 5 lie beyond the first round for most runs, so they also test the cache updates.
    counts, conditional = np.zeros((VOCAB, VOCAB)), np.zeros(2)
    law = two_token_law(target, PROMPT)
    for _ in range(runs):
        tokens, _ = engine.generate(PROMPT, 6)
        assert len(tokens) == 6
        counts[tokens[0], tokens[1]] += 1
        with torch.no_grad():
            logits = target(torch.tensor([PROMPT + tokens[:5]])).logits[0, -1]
        q = torch.softmax(logits, -1).numpy()
        values = np.log(np.maximum(q, 1e-300))
        mean = (q * values).sum()
        conditional += values[tokens[5]] - mean, (q * (values - mean) ** 2).sum()
    expected = law.ravel() * runs
    keep = expected >= 5
    observed = np.append(counts.ravel()[keep], counts.ravel()[~keep].sum())
    expected = np.append(expected[keep], expected[~keep].sum())
    observed, expected = observed[expected > 0], expected[expected > 0]
    chi2, df = ((observed - expected) ** 2 / expected).sum(), len(expected) - 1
    assert (chi2 - df) / np.sqrt(2 * df) < 4
    assert abs(conditional[0]) / np.sqrt(conditional[1]) < 4      # log-likelihood of token 6 given its prefix


@pytest.mark.parametrize("family", ["llama", "opt"])
def test_identical_models_accept_everything(family):
    model = tiny(family, 0)
    engine = TreeEngine(model, model, make_verifier("quotaaccept"), max_length=64)
    tokens, accepted = engine.generate(PROMPT, 40)
    assert len(tokens) == 40 and set(accepted) == {4}


def test_eos_and_length():
    target, draft = tiny("llama", 0), tiny("llama", 1)
    engine = TreeEngine(target, draft, make_verifier("quotaaccept"), max_length=48, eos_ids=[3])
    for _ in range(30):
        tokens, _ = engine.generate(PROMPT, 30)
        assert 3 not in tokens[:-1] and (tokens[-1] == 3 or len(tokens) == 30)
    with pytest.raises(ValueError):
        engine.generate(PROMPT, 48)
