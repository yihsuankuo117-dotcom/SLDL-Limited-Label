#!/usr/bin/env bash
# Train the three methods one after another (run inside tmux on ds04 so it survives logout).
#   bash scripts/run_all.sh            # 2**16 steps each
#   ITERS=16384 bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ITERS=${ITERS:-65536}
mkdir -p logs
for m in supervised pseudo_label fixmatch; do
  python scripts/train.py --method "$m" --iters "$ITERS" "$@" 2>&1 | tee -a "logs/${m}.log"
done
python scripts/plot_results.py
