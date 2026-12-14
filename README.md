# A Difference-in-Differences Test for Benchmark Exposure in Language Models

**Dongyeon Kang and Yuekai Sun**, University of Michigan

Unpublished manuscript, December 2026. [Read the manuscript (PDF)](docs/manuscript/manuscript_v2.pdf)

A model whose training data contained a benchmark can score well on it by recall, and those data are rarely available to
check. This repository contains the code, results and manuscript of a test that detects such exposure from a model's token
log-likelihoods alone. A target model's gap in surprise between a benchmark and a freshly written counterpart is compared
with the same gap in a reference model that has not seen the benchmark, so that model strength and the difference between
the texts cancel. The test is validated on GSM8K, where exposure can be confirmed in training corpora or induced by
training, and then applied to SWE-bench Verified, the standard benchmark for coding agents, where no such check is possible.

## Main results

**Validation on GSM8K.** Of 98 metric combinations screened for K2-Horizon-0.9B, with GSM1k as the counterpart, seven
survive both false discovery rate control and a max-*T* procedure that accounts for the dependence among combinations, and
they replicate on GSM8K's training questions. A placebo model (OLMo-2 before mid-training) and a positive control (OLMo-2
after a mid-training stage that included the GSM8K test set) show which of them to trust. Five respond to the confirmed
exposure and withstand more bias than the placebo allows, while the published Min-K%++ detector and perplexity are
significant in the wrong direction for the placebo. Training DCLM-1B on GSM8K's training questions for 1, 3 and 10 epochs
makes the test questions, which training never showed, 6.7%, 8.6% and 10.1% less perplexing, so exposure to a training
split reaches the test split.

![GSM8K screen and replication](docs/manuscript/fig_gsm8k_v2.png)

**Application to SWE-bench Verified.** Against patches for issues filed since August 2026 in the same repositories, two of
four open-weight models find Verified's gold patches 30% and 25% less perplexing than the reference does, while the
reference finds both sets equally predictable and most of the 92 computable combinations agree. The standard
file-localization check misses one of these models and detects the other only unreliably.

![SWE-bench Verified against a fresh counterpart](docs/manuscript/fig_swebench_v2.png)

## How the test works

For a target model $T$, a reference model $R$, a benchmark $b$ and its fresh counterpart $c$, the estimate is

$$\hat\theta = (\bar S_{T,b} - \bar S_{T,c}) - (\bar S_{R,b} - \bar S_{R,c}),$$

where $\bar S_{M,B}$ is model $M$'s mean item score on set $B$, computed on text units that both tokenizers split alike.
The inner difference removes model strength and the outer difference removes the difference between the texts. Section 3
of the manuscript states the identifying assumption at the level of items and the design choices that make it plausible,
namely length balancing by reweighting within byte-length bands, the choice of reference and adjustment for measured text
properties. Uncertainty comes from a paired item bootstrap with 10,000 replicates, the screen over metric combinations is
controlled by the Benjamini–Hochberg procedure and checked with a bootstrap max-*T* procedure, and a placebo model and
positive controls test the result.

## Repository layout

| Path | Contents |
|---|---|
| `docs/manuscript/` | the manuscript, its LaTeX source in the ICML 2026 style, and its figures |
| `scoring/` | the Hugging Face scorer, which records per-token log-probabilities over the full vocabulary |
| `metrics/` | the 99 metric combinations on shared text units (`proxy_grid.py`), length balancing and the bootstrap (`calibration.py`) |
| `scripts/` | data builders, scoring runs, the GSM8K and SWE-bench analyses, the known-dose training (`train_continued.py`, `greatlakes/`), multiplicity checks and figures |
| `configs/` | one file per model with its pinned revision, `panel.json`, which names the target, reference and comparison models, and one panel per known dose |
| `data/` | manifests of every benchmark file, with dataset revisions, item counts and hashes |
| `results/` | the tables behind the manuscript's figures and tables, the known-dose results (`calibration/`, `train_continued/`), and a provenance record for each scoring run |
| `env/` | environment lock files and setup notes |

## Reproducing the results

The code runs in Python 3.12 environments built with [uv](https://github.com/astral-sh/uv), described in
[`env/README.md`](env/README.md). Local models were scored in float32 on an Apple M1 Pro, and the known-dose checkpoints
were trained on one NVIDIA A40. Every script states its exact invocation in its docstring, and the steps below run them in
order.

**Benchmark files.** These are written to `data/` and not committed (see Data below).

```bash
.venv-ref/bin/python scripts/build_dataset_jsonl.py --dataset openai/gsm8k --config main --benchmark gsm8k --stem gsm8k_test
.venv-ref/bin/python scripts/build_dataset_jsonl.py --dataset openai/gsm8k --config main --split train \
    --benchmark gsm8k_train --stem gsm8k_train
.venv-ref/bin/python scripts/build_dataset_jsonl.py --dataset ScaleAI/gsm1k --benchmark gsm1k --stem gsm1k_test \
    --compare-with data/gsm8k_test.jsonl
```

**GSM8K scoring.** The reference model DCLM-1B runs in its own environment because it is loaded with `open_lm`.

```bash
for s in gsm8k_test gsm1k_test gsm8k_train; do
  .venv-ref/bin/python  scripts/run_scoring.py --config configs/k2_horizon_0.9b.json --items data/$s.jsonl --manifest data/${s}_manifest.json
  .venv-dclm/bin/python scripts/run_scoring.py --config configs/dclm_1b.json        --items data/$s.jsonl --manifest data/${s}_manifest.json
done
for c in olmo2_1b olmo2_1b_stage1; do   # positive control (after mid-training) and placebo (before it)
  for s in gsm8k_test gsm1k_test; do
    .venv-ref/bin/python scripts/run_scoring.py --config configs/$c.json --items data/$s.jsonl --manifest data/${s}_manifest.json
  done
done
.venv-ref/bin/python scripts/run_proxy_grid.py       # 99 combinations, results/proxy_grid_summary.csv
.venv-ref/bin/python scripts/run_train_control.py    # GSM8K training questions, results/train_grid_summary.csv
.venv-ref/bin/python scripts/check_training_data.py --sets gsm8k_test gsm1k   # infini-gram corpus counts
```

**Known doses.** DCLM-1B is trained on GSM8K's training questions on a GPU with about 40 GB, keeping the checkpoints after
epochs 1, 3 and 10 (`scripts/greatlakes/calibration.sbatch` runs this under Slurm). Each checkpoint is then scored like
DCLM-1B under the name `TRI-ML/DCLM-1B+gsm8k-train-ep<k>` (`scripts/greatlakes/score_checkpoint.sh <k>`), and compared
with the original model.

```bash
.venv/bin/python scripts/train_continued.py --out checkpoints --epochs 10 --save 1 3 10
for k in 1 3 10; do
  .venv-ref/bin/python scripts/run_proxy_grid.py --no-report --panel configs/panel_calibration_ep$k.json --work-dir results/calibration/ep$k
  .venv-ref/bin/python scripts/run_train_control.py --panel configs/panel_calibration_ep$k.json --work-dir results/calibration/ep$k
done
```

**SWE-bench Verified.** The target models are scored on an SGLang server that returns the top 1,000 log-probabilities at
each position. Its address is not part of this repository and is read from `LAB_SERVER`.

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

**Numbers, figures and manuscript.**

```bash
.venv-ref/bin/python scripts/run_multiplicity.py     # Benjamini–Hochberg, max-T and the other numbers the manuscript quotes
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
  month  = dec
}
```

Questions and comments are welcome at kangdy@umich.edu.
