"""Continue training DCLM-1B on GSM8K train, saving checkpoints after chosen epochs: the known
doses of the manuscript (Appendix B).

Each training text is the context token, the question, a newline, the answer and the context token,
so every question appears exactly as scripts/run_scoring.py scores it. The learning rate is constant
after a short warmup, so the checkpoint after epoch k of one run is what k passes over the data give.
Weights stay float32 (AdamW state too) and the forward pass runs under bfloat16 autocast. The
checkpoints share DCLM-1B's tokenizer, so scored against the original the reference cancels exactly.

Needs a CUDA GPU with about 40 GB (Great Lakes `spgpu`, A40 48 GB); `.venv-dclm` packages.

    python scripts/train_continued.py --out /tmp/ckpt --epochs 10 --save 1 3 10
    python scripts/train_continued.py --out /tmp/smoke --max-steps 10      # smoke test
"""

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from open_lm.hf import *  # noqa: F401,F403  registers openlm with the transformers Auto classes
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs" / "dclm_1b.json").read_text())


def versions() -> dict:
    import importlib

    out = {"python": sys.version.split()[0]}
    for name in ("torch", "transformers", "open_lm", "numpy"):
        try:
            out[name] = importlib.import_module(name).__version__
        except (ImportError, AttributeError):
            out[name] = None
    out["cuda"] = torch.version.cuda
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/gsm8k_train.jsonl")
    ap.add_argument("--out", required=True, help="checkpoints go to <out>/ep<k>")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--save", type=int, nargs="+", default=[1, 3, 10], help="epochs after which to save")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=20, help="optimizer steps of linear warmup")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4, help="micro-batches per optimizer step")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many optimizer steps and save")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    kw = dict(revision=CFG["revision"])
    tok = AutoTokenizer.from_pretrained(CFG["model_id"], **kw)
    model = AutoModelForCausalLM.from_pretrained(CFG["model_id"], torch_dtype=torch.float32, **kw).cuda()
    assert model.config.attn_name == CFG["attn_impl"], model.config.attn_name
    eos = CFG["context_token_id"]
    assert tok.convert_ids_to_tokens(eos) == CFG["context_token"]

    data = ROOT / args.data
    # split on "\n" only: str.splitlines() also breaks on the U+2028 inside one GSM8K train question
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").split("\n") if line]
    seqs = [[eos] + tok(r["question"] + "\n" + r["answer"], add_special_tokens=False)["input_ids"] + [eos]
            for r in rows]
    assert max(map(len, seqs)) <= CFG["context_length"]
    n_pred = sum(len(s) - 1 for s in seqs)
    print(f"{len(seqs)} texts, {n_pred} predicted tokens per epoch, longest {max(map(len, seqs))}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    model.train()
    out, step, history, t0 = Path(args.out), 0, [], time.time()
    start = datetime.now(timezone.utc)

    def save(name: str, epoch: int) -> None:
        d = out / name
        model.save_pretrained(d, safe_serialization=True)
        tok.save_pretrained(d)
        meta = {"base_model": CFG["model_id"], "base_revision": CFG["revision"], "epoch": epoch,
                "optimizer_steps": step, "args": vars(args), "data": args.data,
                "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(), "n_texts": len(seqs),
                "predicted_tokens_per_epoch": n_pred, "history": history,
                "gpu": torch.cuda.get_device_name(), "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
                "start_time": start.isoformat(), "saved_time": datetime.now(timezone.utc).isoformat(),
                "versions": versions()}
        (d / "training_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"  saved {d}")

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(seqs)))
        random.Random(args.seed + epoch).shuffle(order)
        micro = [order[i:i + args.micro_batch] for i in range(0, len(order), args.micro_batch)]
        loss_sum, tok_sum, t_epoch = 0.0, 0, time.time()
        for g in range(0, len(micro), args.accum):
            group = micro[g:g + args.accum]
            n_tok = sum(len(seqs[j]) - 1 for mb in group for j in mb)  # tokens this optimizer step predicts
            for mb in group:
                length = max(len(seqs[j]) for j in mb)
                x = torch.full((len(mb), length), eos, dtype=torch.long)
                mask = torch.zeros((len(mb), length - 1), dtype=torch.bool)
                for r, j in enumerate(mb):  # right padding: causal attention never looks at it
                    x[r, : len(seqs[j])] = torch.tensor(seqs[j])
                    mask[r, : len(seqs[j]) - 1] = True
                x, mask = x.cuda(), mask.cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x, use_cache=False).logits[:, :-1]  # open_lm caches keys unless told not to
                nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1),
                                      reduction="none").masked_select(mask.reshape(-1))
                (nll.sum() / n_tok).backward()
                loss_sum, tok_sum = loss_sum + float(nll.sum()), tok_sum + int(mask.sum())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0 or step == args.max_steps:
                print(f"  epoch {epoch} step {step}: loss {loss_sum / tok_sum:.4f}, "
                      f"{tok_sum / (time.time() - t_epoch):.0f} tok/s, "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            if args.max_steps and step >= args.max_steps:
                history.append({"epoch": epoch, "loss": loss_sum / tok_sum, "steps": step})
                save("smoke", epoch)
                return
        history.append({"epoch": epoch, "loss": loss_sum / tok_sum, "steps": step,
                        "elapsed_s": round(time.time() - t0, 1)})
        print(f"epoch {epoch}: mean loss {loss_sum / tok_sum:.4f}, {time.time() - t0:.0f} s", flush=True)
        if epoch in args.save:
            save(f"ep{epoch}", epoch)


if __name__ == "__main__":
    main()
