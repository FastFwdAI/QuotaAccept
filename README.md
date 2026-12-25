<div align="center">

<img src="assets/hero.webp" width="100%" alt="QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding">

<p>Zhi-Kai Chen, Mo-Han Ding, Wen-Hao Guo, De-Chuan Zhan, Han-Jia Ye</p>

<p><a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-8ff0d2?style=for-the-badge&labelColor=063129" alt="License: MIT"></a> <a href="#installation"><img src="https://img.shields.io/badge/Python-3.10%2B-1fa98a?style=for-the-badge&labelColor=063129&logo=python&logoColor=white" alt="Python: 3.10+"></a> <a href="#installation"><img src="https://img.shields.io/badge/PyTorch-2.7-ffb04a?style=for-the-badge&labelColor=063129&logo=pytorch&logoColor=white" alt="PyTorch: 2.7"></a> <a href="#method"><img src="https://img.shields.io/badge/Output-lossless-e9fff7?style=for-the-badge&labelColor=063129" alt="Output: lossless"></a></p>

<b><a href="#method">Method</a> · <a href="#results">Results</a> · <a href="#installation">Installation</a> · <a href="#quick-start">Quick start</a> · <a href="#benchmark">Benchmark</a> · <a href="#citation">Citation</a></b>

<sub>Official PyTorch implementation</sub>

</div>

<br>

<img src="assets/stats.png" width="100%" alt="1.76 times the speed of autoregressive decoding on OPT; 87.97% first-node acceptance against a joint optimum of 89.08%; best speed and accept length on 3 model pairs; no change to the output distribution.">

In multi-candidate speculative decoding, the draft model proposes several candidates for the next token, and accepting any one of them lets decoding continue along its branch. **QuotaAccept** treats the target probability of each token as a quota shared by all checks and reserves as much of it as the later checks can use.

- 🎯 **Exact.** The output follows the target distribution for all $p$, $q$ and any number of candidates.
- 🏆 **Optimal.** No exact sequential verifier accepts a candidate with higher probability.
- ⚡ **Fast.** One-dimensional root finding, most of which a single pass over the vocabulary avoids.
- 🔌 **Drop-in.** It replaces the verifier at each node of a draft tree. No training, no change to the models.

## 🐿️ How it works

<img src="assets/demo.webp" width="100%" alt="Animation: the target probability of each token is split into quotas for three checks and a fallback; candidates are tested in order; the output matches the target distribution, and QuotaAccept accepts a candidate more often than SpecInfer.">

<a id="method"></a>

## 🧠 Method

<p align="center">
  <img src="assets/method.png" width="100%" alt="Overview of QuotaAccept">
</p>
<p align="center"><em>(a) Position-specific thresholds determine how much of each token's target probability goes to each check and how much remains for fallback. (b) With two candidates, the gain in acceptance at the second check outweighs the loss at the first. (c) The target model verifies the tree in one pass; at each visited node, QuotaAccept tests the children in draw order and follows the first child it accepts.</em></p>

At a node with target law $p$, draft law $q$ and candidates $X_1,\dots,X_b\sim q$, let $r(y)=p(y)/q(y)$. Check $j$ accepts $X_j=y$ with probability

```math
a_j(y)=\min\Bigl\{1,\ \frac{(r(y)-D_{j+1})_+}{D_j-D_{j+1}}\Bigr\},
```

and if all checks reject, the token is drawn from $p'(y)\propto(p(y)-D_1\,q(y))_+$. With $\varphi(D)=\sum_y(D\,q(y)-p(y))_+$, the thresholds solve

```math
\varphi(D_j)=x+D_{j+1}\quad(j=1,\dots,b),\qquad D_{b+1}=0,\qquad D_1-D_2=1.
```

The only unknown is the fallback probability $x$, the root of an increasing function on $[0,1]$. A candidate is accepted with probability $1-x$.

| | |
|:--|:--|
| [`rule.py`](quotaaccept/rule.py) | Algorithm 1: thresholds, acceptance probabilities, fallback |
| [`fast.py`](quotaaccept/fast.py) | the same rule, decided from bounds on the thresholds |
| [`buckets.py`](quotaaccept/buckets.py), [`bounds.py`](quotaaccept/bounds.py) | one pass over the vocabulary, and the bounds it gives |
| [`engine.py`](quotaaccept/engine.py) | draft trees, static KV caches and CUDA graphs |
| [`baselines/`](quotaaccept/baselines) | SpecInfer, K-SEQ and IS-LP |

<a id="results"></a>

## 📈 Results

<img src="assets/results.png" width="100%" alt="Speedup over autoregressive decoding and first-node acceptance for SpecInfer, K-SEQ, IS-LP and QuotaAccept on three model pairs">

SpecBench, draft tree $(4,2,1,1)$, 64 tokens per prompt, one RTX PRO 6000. Throughput includes prefill; accept length is the mean number of draft tokens accepted per round.

<table>
<thead>
<tr><th rowspan="2">T</th><th rowspan="2">Method</th><th colspan="3">OLMo 2 (1B → 13B)</th><th colspan="3">Llama 3 (1B → 8B)</th><th colspan="3">OPT (125M → 13B)</th></tr>
<tr><th>tok/s</th><th>× AR</th><th>Length</th><th>tok/s</th><th>× AR</th><th>Length</th><th>tok/s</th><th>× AR</th><th>Length</th></tr>
</thead>
<tbody align="center">
<tr><td rowspan="5">1.0</td><td align="left">AR</td><td>42.87</td><td>1.00</td><td>–</td><td>68.34</td><td>1.00</td><td>–</td><td>47.14</td><td>1.00</td><td>–</td></tr>
<tr><td align="left">SpecInfer</td><td>62.96</td><td>1.47</td><td>2.59</td><td>71.72</td><td>1.05</td><td>2.88</td><td>77.12</td><td>1.64</td><td>1.92</td></tr>
<tr><td align="left">K-SEQ</td><td>63.76</td><td>1.49</td><td>2.66</td><td>72.83</td><td>1.07</td><td>2.97</td><td>79.89</td><td>1.69</td><td>2.05</td></tr>
<tr><td align="left">IS-LP</td><td>62.67</td><td>1.46</td><td>2.67</td><td>71.97</td><td>1.05</td><td>3.02</td><td>70.73</td><td>1.50</td><td>1.72</td></tr>
<tr><td align="left"><b>QuotaAccept</b></td><td><b>65.53</b></td><td><b>1.53</b></td><td><b>2.77</b></td><td><b>74.59</b></td><td><b>1.09</b></td><td><b>3.06</b></td><td><b>83.00</b></td><td><b>1.76</b></td><td><b>2.19</b></td></tr>
<tr><td rowspan="5">0.7</td><td align="left">AR</td><td>42.88</td><td>1.00</td><td>–</td><td>68.34</td><td>1.00</td><td>–</td><td>47.14</td><td>1.00</td><td>–</td></tr>
<tr><td align="left">SpecInfer</td><td>62.77</td><td>1.46</td><td>2.59</td><td>72.58</td><td>1.06</td><td>2.93</td><td>84.01</td><td>1.78</td><td>2.21</td></tr>
<tr><td align="left">K-SEQ</td><td>63.43</td><td>1.48</td><td>2.65</td><td>72.85</td><td>1.07</td><td>2.97</td><td>85.93</td><td>1.82</td><td>2.32</td></tr>
<tr><td align="left">IS-LP</td><td>62.59</td><td>1.46</td><td>2.67</td><td>72.08</td><td>1.05</td><td>3.03</td><td>82.17</td><td>1.74</td><td>2.22</td></tr>
<tr><td align="left"><b>QuotaAccept</b></td><td><b>64.46</b></td><td><b>1.50</b></td><td><b>2.71</b></td><td><b>74.12</b></td><td><b>1.08</b></td><td><b>3.04</b></td><td><b>87.77</b></td><td><b>1.86</b></td><td><b>2.40</b></td></tr>
</tbody>
</table>

Probability (%) of accepting one of $b=4$ candidates at the first node, $T=1.0$. *Optimal* sees all candidates jointly.

| Model pair | SpecInfer | K-SEQ | IS-LP | **QuotaAccept** | Optimal |
|:--|:--:|:--:|:--:|:--:|:--:|
| OLMo 2 (1B → 13B) | 79.75 | 81.41 | 83.10 | **83.87** | 84.42 |
| Llama 3 (1B → 8B) | 71.80 | 73.13 | 74.50 | **75.02** | 75.31 |
| OPT (125M → 13B) | 81.48 | 84.18 | 70.50 | **87.97** | 89.08 |

<a id="installation"></a>

## ⚙️ Installation

```bash
git clone https://github.com/FastFwdAI/QuotaAccept.git && cd QuotaAccept
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

Python 3.10+, PyTorch 2.7.1 (CUDA 12.8), Triton 3.3.1, Transformers 4.51.3 and a C compiler.

<a id="quick-start"></a>

## 🚀 Quick start

One node, on the CPU:

```bash
python scripts/verify_one_node.py
```

Generation with a draft tree:

```bash
python scripts/generate.py \
    --target allenai/OLMo-2-1124-13B-Instruct \
    --draft allenai/OLMo-2-0425-1B-Instruct \
    --prompt "Explain speculative decoding to a high-school student."
```

In your own decoder, call the verifier on the children of each visited node:

```python
import numpy as np
from quotaaccept import QuotaAccept

verifier = QuotaAccept()
rng = np.random.default_rng(0)

# p, q: float64 probability vectors; candidates: token ids drawn i.i.d. from q
j, token = verifier(p, q, candidates, rng)      # j = -1: fallback token
```

<a id="benchmark"></a>

## 🏁 Benchmark

Download `question.jsonl` from [Spec-Bench](https://github.com/hemingkx/Spec-Bench) and run

```bash
python scripts/benchmark.py --questions question.jsonl --temperature 1.0 --out runs/olmo2.json \
    --target allenai/OLMo-2-1124-13B-Instruct --draft allenai/OLMo-2-0425-1B-Instruct
```

| Pair | `--target` | `--draft` |
|:--|:--|:--|
| OLMo 2 | `allenai/OLMo-2-1124-13B-Instruct` | `allenai/OLMo-2-0425-1B-Instruct` |
| Llama 3 | `meta-llama/Llama-3.1-8B-Instruct` | `meta-llama/Llama-3.2-1B-Instruct` |
| OPT | `facebook/opt-13b` | `facebook/opt-125m` |

`--methods` selects among `ar`, `specinfer`, `kseq`, `is-lp` and `quotaaccept`; `--branching` sets the draft tree.

<a id="tests"></a>

## ✅ Tests

```bash
pip install pytest && pytest
```

<a id="citation"></a>

## 📝 Citation

```bibtex
@article{chen2026quotaaccept,
  title  = {QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding},
  author = {Chen, Zhi-Kai and Ding, Mo-Han and Guo, Wen-Hao and Zhan, De-Chuan and Ye, Han-Jia},
  year   = {2026}
}
```

<a id="license"></a>

## 📄 License

[MIT](LICENSE)
