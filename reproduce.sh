#!/bin/bash
# Option 1 of README.md: reproduce the results of the paper with the ten trained models.
# Needs the three downloaded HDF5 files in data/ (see README.md); the normalized ten-fold file is
# built from them first if it is not there yet. The prediction step uses a GPU if one is
# available; the pulse fits use WORKERS processes (default 4).
#
# Usage, from this folder:  bash reproduce.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

if [ ! -f data/normalized_kfold_centered.h5 ]; then
    echo "=== Dataset: normalized ten-fold file for the ConvTransformer (~15 minutes)"
    python dataset/normalize_kfold_centered.py
fi

echo "=== ConvTransformer: predictions of the ten trained models"
(cd ConvTransformer && python predict.py && python plot_predictions.py && python velocity_error_bins.py)

echo "=== Traditional estimators: pulse fits, calibrations, comparison with the model"
(cd no_ml && python fit_all.py --workers "${WORKERS:-4}" && python rise_time_plot.py \
    && python qi_qt_plot.py && python compare_with_ml.py)

echo "=== Paper figures"
python dataset/histograms.py
python make_paper_figures.py
