# A Difference-in-Differences Test for Benchmark Exposure in Language Models

**Dongyeon Kang and Yuekai Sun**, University of Michigan

Unpublished manuscript, November 2026. [Read the manuscript (PDF)](docs/manuscript/manuscript_v2.pdf)

A model whose training data contained a benchmark can score well on it by recall, and its training data are rarely
available to check. This repository contains the code, results and manuscript of a test that detects such exposure from a
model's token log-likelihoods alone. A target model's surprise gap between a benchmark and a freshly written counterpart is
compared with the same gap in a reference model that has not seen the benchmark, so that model strength and text difficulty
cancel. The test is first validated on GSM8K, where exposure can be confirmed in training corpora, and then applied to
SWE-bench Verified, the standard benchmark for coding agents, where no such confirmation is possible.

## Main results

**Validation on GSM8K.** Five of 99 candidate metrics show exposure of K2-Horizon-0.9B to GSM8K under false discovery rate
control, four of them also under a family-wise procedure that accounts for the dependence among metrics, and the signal
replicates on held-out GSM8K training questions. One of them, rank with Gaussian weights, also responds to a confirmed
exposure, an OLMo-2 checkpoint whose mid-training corpus contained the GSM8K test set, while staying near zero for models with
little measured exposure.

![GSM8K screen and replication](docs/manuscript/fig_gsm8k_v2.png)

**Application to SWE-bench Verified.** Against 263 issues filed since August 2026 in the same repositories, two of four
open-weight models predict Verified's gold patches far better than those of the fresh issues, while the reference model finds
both sets equally predictable. The standard file-localization check misses one of these models and detects the other only
unreliably.

![SWE-bench Verified against a fresh counterpart](docs/manuscript/fig_swebench_v2.png)

## How the test works

For a target model $T$, a reference model $R$, a benchmark $b$ and its fresh counterpart $c$, the estimate is

$$\hat\theta = (\bar S_{T,b} - \bar S_{T,c}) - (\bar S_{R,b} - \bar S_{R,c}),$$

where $\bar S_{M,B}$ is model $M$'s mean item score on set $B$, computed on text units that both tokenizers split alike. The
inner difference removes model strength and the outer difference removes text difficulty. Section 3 of the manuscript states
the identifying assumption at the level of items and the design choices that make it plausible, namely length matching, the
choice of reference and adjustment for measured text properties. Uncertainty comes from a paired item bootstrap with 10,000
replicates, and the screen over 99 metrics is controlled by the Benjamini–Hochberg procedure and checked with a bootstrap
max-*T* procedure.

## Repository layout

| Path | Contents |
|---|---|
| `docs/manuscript/` | the manuscript, its LaTeX source in the ICML 2026 style, and its figures |
| `scoring/` | the Hugging Face scorer, which records per-token log-probabilities over the full vocabulary |
| `metrics/` | the 99 metric combinations on shared text units (`proxy_grid.py`), length matching and the bootstrap (`calibration.py`) |
| `scripts/` | data builders, scoring runs, the GSM8K and SWE-bench analyses, multiplicity checks and figures |
| `configs/` | one file per model with its pinned revision, and `panel.json`, which names the target, reference and comparison models |
| `data/` | manifests of every benchmark file, with dataset revisions, item counts and hashes |
| `results/` | the tables behind the manuscript's figures and tables, and a provenance record for each scoring run |
| `env/` | environment lock files and setup notes |

## Reproducing the results

The code runs in three Python 3.12 environments built with [uv](https://github.com/astral-sh/uv), described in
[`env/README.md`](env/README.md). Local models were scored in float32 on an Apple M1 Pro. Every script states its exact
invocation in its docstring, and the steps below run them in order.

**Benchmark files.** These are written to `data/` and not committed (see Data below).

```bash
.venv-ref/bin/python scripts/build_dataset_jsonl.py --dataset openai/gsm8k --config main --benchmark gsm8k --stem gsm8k_test
.venv-ref/bin/python scripts/build_dataset_jsonl.py --dataset openai/gsm8k --config main --split train \
    --benchmark gsm8k_train --stem gsm8k_train
.venv-ref/bin/python scripts/build_dataset_jsonl.py --dataset ScaleAI/gsm1k --benchmark gsm1k --stem gsm1k_test \
    --compare-with data/gsm8k_test.jsonl
```

**GSM8K scoring and analysis.** The reference model DCLM-1B runs in its own environment because it is loaded with `open_lm`.

```bash
for s in gsm8k_test gsm1k_test gsm8k_train; do
  .venv-ref/bin/python  scripts/run_scoring.py --config configs/k2_horizon_0.9b.json --items data/$s.jsonl --manifest data/${s}_manifest.json
  .venv-dclm/bin/python scripts/run_scoring.py --config configs/dclm_1b.json        --items data/$s.jsonl --manifest data/${s}_manifest.json
done
for c in olmo2_1b olmo2_1b_stage1 tinyllama_1.1b; do   # positive control and placebo models
  for s in gsm8k_test gsm1k_test; do
    .venv-ref/bin/python scripts/run_scoring.py --config configs/$c.json --items data/$s.jsonl --manifest data/${s}_manifest.json
  done
done
.venv-ref/bin/python scripts/run_proxy_grid.py       # 99 combinations, results/proxy_grid_summary.csv
.venv-ref/bin/python scripts/run_train_control.py    # replication on GSM8K train
.venv-ref/bin/python scripts/run_multiplicity.py     # Benjamini–Hochberg and max-T
.venv-ref/bin/python scripts/check_training_data.py --sets gsm8k_test gsm1k   # infini-gram corpus counts
```

**SWE-bench Verified.** The target models are scored on an SGLang server that returns the top 1,000 log-probabilities at each
position. Its address is not part of this repository and is read from `LAB_SERVER`.

```bash
.venv-ref/bin/python scripts/build_dataset_jsonl.py --dataset princeton-nlp/SWE-bench --benchmark swebench \
    --stem swebench_test --text-field problem_statement --answer-field patch --id-field instance_id
.venv-ref/bin/python scripts/build_swebench_verified.py
.venv-ref/bin/python scripts/build_swebench_control.py         # 263 issues opened since 2026-08-01
.venv-ref/bin/python scripts/fetch_control_patches.py
.venv-ref/bin/python scripts/build_swebench_patch_sets.py verified
.venv-ref/bin/python scripts/build_swebench_patch_sets.py control

for s in swebench_verified swebench_control swebench_verified_patch swebench_control_patch; do
  m=$s; [ $s = swebench_verified ] && m=swebench_test
  .venv-dclm/bin/python scripts/run_scoring.py --config configs/dclm_1b.json --items data/$s.jsonl --manifest data/${m}_manifest.json
done

export LAB_SERVER=http://your-server:8000
for t in glm-5.3 kimi-k3.1-pro qwen36-35b-a3b k2-horizon-mova; do
  for s in swebench_verified swebench_control swebench_verified_patch swebench_control_patch; do
    .venv-ref/bin/python scripts/run_sglang_topk.py --model $t --benchmark $s --items-in results/runs/TRI-ML_DCLM-1B__${s}__raw.parquet
  done
  .venv-ref/bin/python scripts/run_swebench_did.py --model $t
  .venv-ref/bin/python scripts/run_swebench_did.py --model $t --bench swebench_verified_patch --control swebench_control_patch
done
.venv-ref/bin/python scripts/run_localization.py --models glm-5.3 kimi-k3.1-pro qwen36-35b-a3b k2-horizon-mova
```

**Figures and manuscript.**

```bash
.venv-plot/bin/python scripts/plot_manuscript_figures.py
cd docs/manuscript && pdflatex manuscript_v2 && bibtex manuscript_v2 && pdflatex manuscript_v2 && pdflatex manuscript_v2
```

## Data

Benchmark text is not redistributed here, since copies of test sets on the public web are exactly what this work measures.
The builders above regenerate every file from its original source, and the manifests in `data/` record the dataset revision,
item count and hash of each file, so a rebuilt file can be checked against the one the results were computed from.

## Citation

```bibtex
@unpublished{kang2026benchmark,
  author = {Kang, Dongyeon and Sun, Yuekai},
  title  = {A Difference-in-Differences Test for Benchmark Exposure in Language Models},
  note   = {Unpublished manuscript},
  year   = {2026},
  month  = nov
}
```

Questions and comments are welcome at kangdy@umich.edu.
