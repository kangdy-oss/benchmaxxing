# Environments

Three isolated venvs, all created with `uv` and Python 3.12. Run every command from the repo root.
They must stay separate: open_lm needs transformers 4.x, `.venv-ref` uses transformers 5.x.

| venv | purpose | key pins |
|---|---|---|
| `.venv-ref` | K2-Horizon-0.9B scoring, data prep, metrics, tests | transformers 5.17.0, torch 2.14.0 |
| `.venv-dclm` | DCLM-1B reference model only (open_lm) | transformers 4.57.6, torch 2.14.0, xformers stub |
| `.venv-plot` | manuscript figures | pandas, matplotlib (no torch) |

## 1. Rebuild `.venv-ref`

```bash
uv venv -p 3.12 .venv-ref
# torch FIRST, so the platform build is chosen before anything else pins it
uv pip install --python .venv-ref/bin/python torch
uv pip install --python .venv-ref/bin/python -r env/requirements-ref.lock.txt
```

On CUDA or CPU-only machines, install the torch build for that platform (see pytorch.org) instead of the
plain `torch` line above.

## 2. Rebuild `.venv-dclm`

```bash
uv venv -p 3.12 .venv-dclm
# import-only xformers stub, RELATIVE path (the lock file's "-e file:///Users/..." line is machine-specific)
uv pip install --python .venv-dclm/bin/python -e scripts/stubs/xformers
# open_lm pinned to the commit used for these results, without its dependency set
uv pip install --python .venv-dclm/bin/python --no-deps \
  "open_lm @ git+https://github.com/mlfoundations/open_lm.git@9bb92ef1689333534b7057942a20d18a46d1fa52"
uv pip install --python .venv-dclm/bin/python torch "transformers==4.57.6"
```

Why the stub: open_lm hard-depends on xformers, which has no macOS wheel and fails to build under Apple
clang, yet it imports `xformers.ops` at module load. The stub satisfies the import and raises if any
xformers symbol is actually called.

## 3. Rebuild `.venv-plot`

```bash
uv venv -p 3.12 .venv-plot
uv pip install --python .venv-plot/bin/python -r env/requirements-plot.lock.txt
```

## 4. Rebuild the training environment (CUDA GPU)

The known-dose checkpoints (manuscript, Appendix B) were trained with `scripts/train_continued.py` on one
NVIDIA A40 (48 GB), in a `.venv` built as below. `env/requirements-greatlakes.lock.txt` records the versions
this produced, including torch's CUDA 13.0 build.

```bash
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python torch==2.14.0
uv pip install --python .venv/bin/python -e scripts/stubs/xformers
uv pip install --python .venv/bin/python --no-deps \
  "open_lm @ git+https://github.com/mlfoundations/open_lm.git@9bb92ef1689333534b7057942a20d18a46d1fa52"
uv pip install --python .venv/bin/python transformers==4.57.6 huggingface-hub==0.36.2 tokenizers==0.22.2 \
  safetensors==0.8.0 numpy==2.5.3 pandas==3.0.6 pyarrow==25.0.1
```

`scripts/greatlakes/calibration.sbatch` runs the training under Slurm (set its account first), and
`scripts/greatlakes/score_checkpoint.sh` copies one checkpoint back and scores it with `.venv-dclm`, as DCLM-1B
itself is scored.

## 5. Porting to another machine / GPU

1. **Device**: leave `"device": "auto"` in the model configs (resolves cuda → mps → cpu), or set it
   explicitly. Each run prints `device_requested` and `device_used`; record the latter with results.
2. **torch**: install the build for that platform first, then the rest of the lock file.
3. **xformers**: on GPU, real xformers can be installed instead of the stub. Keep
   `"attn_impl": "torch_attn"` in `configs/dclm_1b.json` to reproduce these numbers. If you switch to
   xformers attention, report the difference rather than silently replacing the numbers.

## 6. Never change silently

Changing any of these invalidates comparisons with existing results. Change them only deliberately, and
record the change:

- **Model revisions**: K2-Horizon `d0a0fa251a3ad685bd55efae6321eaeab7ef9156`, DCLM-1B
  `f43c272dab1b06bc5fdd6bbb5819f8a30ef2833b` (pinned in `configs/`).
- **Active models**: target K2-Horizon-0.9B, reference DCLM-1B. They are listed in
  `configs/panel.json`, which is what the metric scripts read.
- **Dataset revision**: GSM8K `740312add88f781978c0658806c59bc2815b9866` (in `data/gsm8k_test_manifest.json`).
- **BOS / context-token rule**: prepend the model's BOS if defined, else its end-of-document token.
  K2-Horizon `<|begin_of_text|>` (0); DCLM-1B `<|endoftext|>` (0).
- **Vocabulary normalization**: log-softmax over the first `len(tokenizer)` output rows.
- **float32 as the reference precision**: bf16 and GPU backends are parity-checked against it, never
  substituted for it.
