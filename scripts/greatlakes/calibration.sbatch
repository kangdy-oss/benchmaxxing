#!/bin/bash
# Training for the known doses (manuscript, Appendix B): DCLM-1B trained on GSM8K train for 10 epochs
# (scripts/train_continued.py), with checkpoints after epochs 1, 3 and 10 written straight to scratch, so a job
# stopped by the account's time limit keeps those already saved. ~/benchmaxxing_gl/checkpoints points
# there. The checkpoints are scored on the Mac, one at a time: scripts/greatlakes/score_checkpoint.sh.
#SBATCH --job-name=bmx-calibration
#SBATCH --account=<account>
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.log
source "$HOME/benchmaxxing_gl/scripts/greatlakes/common.sh"

OUT=/scratch/<account>/$USER/calibration
mkdir -p "$OUT"
ln -sfn "$OUT" checkpoints
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$PY" scripts/train_continued.py --out "$OUT" --epochs 10 --save 1 3 10
du -sh "$OUT"/*
