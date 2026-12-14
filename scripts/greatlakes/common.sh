# Shared by the Great Lakes jobs: paths, and a scoring config for a local checkpoint.
# The working copy is ~/benchmaxxing_gl (code, data, .venv). calibration.sbatch saves its checkpoints to scratch;
# smoke.sbatch works in the node's /tmp only.
set -euo pipefail
cd "$HOME/benchmaxxing_gl"
PY=.venv/bin/python
export HF_HUB_OFFLINE=1  # DCLM-1B was downloaded on the login node; jobs read only that copy
W=/tmp/bmx-$SLURM_JOB_ID-$$  # one per shell: calibration.sbatch runs smoke.sbatch inside itself
mkdir -p "$W" logs
trap 'rm -rf "$W"' EXIT

ckpt_config() {  # <checkpoint dir> <tag>: DCLM-1B's config with its own name and local weights
  "$PY" - "$1" "$2" <<'PYEOF'
import json, sys
c = json.load(open("configs/dclm_1b.json"))
c.update(model_id=f"TRI-ML/DCLM-1B+gsm8k-train-{sys.argv[2]}", run_name=f"TRI-ML/DCLM-1B+gsm8k-train-{sys.argv[2]}",
         load_path=sys.argv[1], revision="local")
print(json.dumps(c, indent=2))
PYEOF
}

score() {  # <config> <set: gsm8k | gsm1k | gsm8k_train> [extra run_scoring args]
  local cfg=$1 set=$2; shift 2
  local items=data/${set}_test.jsonl manifest=data/${set}_test_manifest.json
  if [ "$set" = gsm8k_train ]; then items=data/gsm8k_train.jsonl; manifest=data/gsm8k_train_manifest.json; fi
  "$PY" scripts/run_scoring.py --config "$cfg" --items "$items" --manifest "$manifest" --progress-every 500 "$@"
}

orig_config() {  # the original DCLM-1B, scored here under its own name so it can sit beside the Mac runs
  "$PY" - <<'PYEOF'
import json
c = json.load(open("configs/dclm_1b.json"))
c.update(run_name="TRI-ML/DCLM-1B-greatlakes")
print(json.dumps(c, indent=2))
PYEOF
}
