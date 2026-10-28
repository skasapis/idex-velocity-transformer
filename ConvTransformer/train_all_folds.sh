#!/bin/bash
# Train the ten fold models of the paper from scratch (Option 2 of ../README.md) and plot their
# predictions. The defaults of train.py are the settings of the paper. Each fold takes ~40 minutes on
# one GPU, about 20 of which are spent loading the data, and needs ~32 GB of memory.
#
# Writes models_retrained/ and results_retrained/ (v_kfold_predictions.csv and the figures); the
# models and predictions of the paper in models/ and results/ are left untouched.
#
# Usage, from this folder:    bash train_all_folds.sh [--data_dir /path/to/data]
# On a Slurm cluster, e.g.:   sbatch --gres=gpu:1 --mem=48G --time=12:00:00 train_all_folds.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

rm -f results_retrained/v_kfold_predictions.csv          # train.py appends to it
for fold in 1 2 3 4 5 6 7 8 9 10; do
    echo "=== fold ${fold} ==="
    uv run python train.py --fold "${fold}" "$@"
done
uv run python plot_predictions.py --out_dir results_retrained
uv run python velocity_error_bins.py --out_dir results_retrained
