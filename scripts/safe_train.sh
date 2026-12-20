#!/usr/bin/env bash
# Run a Python training command at low priority so the desktop stays usable.
#
# Usage:
#   scripts/safe_train.sh -m training.pretrain --config configs/continue_v2.yaml
#   ABHIAI_THREADS=4 scripts/safe_train.sh -m training.finetune --max-steps 300
#
# It caps BLAS/OpenMP threads, uses nice priority 19, and best-effort low I/O
# priority.  The training code itself also calls torch.set_num_threads() using
# ABHIAI_THREADS, so interactive work keeps CPU headroom.
set -euo pipefail

THREADS="${ABHIAI_THREADS:-6}"
export ABHIAI_THREADS="$THREADS"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
export PYTHONUNBUFFERED=1

cd "$(dirname "$0")/.."
exec nice -n 19 ionice -c2 -n7 .venv/bin/python "$@"
