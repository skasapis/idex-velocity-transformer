#!/bin/bash
#SBATCH --job-name=idex_pulse_fits
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=01:00:00
# Pulse fits of all impacts and the fit pages (fit_all.py) as a Slurm job, ~2 minutes on 24 cores.
# Activate the Python environment of ../requirements.txt, then submit from this folder:
#   sbatch run_fits.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
python fit_all.py --workers "${SLURM_CPUS_PER_TASK:-1}"
