#!/bin/bash
# On the Mac: fetch one calibration checkpoint from Great Lakes (calibration.sbatch) and score it on GSM8K test,
# GSM1k and GSM8K train with the reference's own backend and precision (.venv-dclm, float32), under the name
# TRI-ML/DCLM-1B+gsm8k-train-ep<k>. The local copy (5.2 GiB) is deleted afterwards; the checkpoint stays on
# scratch. Its training metadata goes to results/train_continued/ep<k>.json.
#   bash scripts/greatlakes/score_checkpoint.sh 1        # then 3, then 10; one at a time (16 GB Mac)
set -euo pipefail
k=$1
cd "$(dirname "$0")/../.."
D=${TMPDIR:-/tmp}/bmx-ep$k
rsync -rt --partial "greatlakes:benchmaxxing_gl/checkpoints/ep$k/" "$D/"  # not -a: macOS's openrsync will not copy scratch's setgid bit
mkdir -p results/train_continued
cp "$D/training_metadata.json" "results/train_continued/ep$k.json"
.venv-dclm/bin/python - "$D" "$k" > "$D.json" <<'EOF'
import json, sys
c = json.load(open("configs/dclm_1b.json"))
name = f"TRI-ML/DCLM-1B+gsm8k-train-ep{sys.argv[2]}"
c.update(model_id=name, run_name=name, load_path=sys.argv[1], revision="local")
print(json.dumps(c, indent=2))
EOF
for set in gsm8k_test gsm1k_test gsm8k_train; do
  .venv-dclm/bin/python scripts/run_scoring.py --config "$D.json" --items "data/$set.jsonl" \
    --manifest "data/${set}_manifest.json" --progress-every 500
done
rm -rf "$D" "$D.json"
