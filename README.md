# IDEX impact speeds with machine learning

## Reproducibility Steps

### Initial setup

First, clone the repository.
To set up the virtual environment and install dependencies, install [uv](https://docs.astral.sh/uv/getting-started/installation/) if you don't have
it already.
Finally, run `uv sync`.

Create a folder under the cloned repository called `data/`, and download the three impact-centered HDF5 files (14.6 GB: `train_centered.h5`, `val_centered.h5`, `test_centered.h5`) from the [Zenodo archive](https://doi.org/10.5281/zenodo.23461742) into that folder.
Once that's done, you may process the normalized dataset:
```shell
uv run dataset/normalize_kfold_centered.py
```
This takes about 15 minutes.
Once complete, check that `data/normalized_kfold_centered.h5` was generated.

### Reproducing the results without re-training

This step could take take ~35 minutes with a CUDA or MPS GPU.
It is recommended to run it with a GPU.
From the root of the repository, run:

```shell
bash reproduce.sh
```

# Old README

Code, trained models and results for the paper *Using Transformers to Characterize IMAP/IDEX
Interstellar and Interplanetary Dust Velocities* (Kasapis et al., in preparation).

A convolutional transformer (ConvTransformer) predicts the speed of a dust impact from the full
waveforms of the six channels of the Interstellar Dust Experiment (IDEX) on NASA's IMAP mission. It
is trained and evaluated with ten-fold cross-validation on 4136 dust-accelerator impacts recorded
with the IDEX engineering model in 2025, and compared with the two traditional IDEX speed
estimators, the target rise time and the ion-grid to target charge ratio.

## Contents

| Folder / file | What it does |
|---|---|
| `dataset/` | Builds the HDF5 files from the raw oscilloscope recordings; dataset figure |
| `ConvTransformer/` | The model: training, prediction with the trained models, figures; `models/` holds the ten trained models of the paper |
| `no_ml/` | The traditional estimators: pulse fits, rise-time and Q<sub>I</sub>/Q<sub>T</sub> calibrations, comparison with the model |
| `make_paper_figures.py` | The baseline and speed-comparison figures of the paper |
| `reproduce.sh` | Option 1 below in one command |

Each folder has its own README with the details.

## Setup

```bash
pip install -r requirements.txt
```

The code was tested with Python 3.13 and the package versions in `requirements.txt`. Running the
ConvTransformer is much faster on a CUDA GPU; training requires one.

**Data.** Download the three HDF5 files (14.6 GB) from Zenodo, [doi:10.5281/zenodo.23461742](https://doi.org/10.5281/zenodo.23461742), into `data/`:

```
data/train_centered.h5     11.6 GB   impact-centered waveforms in volts, reference speeds and masses
data/val_centered.h5        1.5 GB
data/test_centered.h5       1.5 GB
```

The ConvTransformer reads a fourth file with the normalized waveforms and the ten folds, which you
build once from these three (~15 minutes, 12.9 GB):

```bash
python dataset/normalize_kfold_centered.py     # -> data/normalized_kfold_centered.h5
```

All scripts look for the data in `data/` by default and take a `--data-dir` / `--data_dir` option
otherwise. `dataset/README.md` shows how the files are built from the raw recordings.

**Models.** The ten trained models of the paper are in `ConvTransformer/models/`, one per fold.

## Option 1: reproduce the results of the paper with the trained models

```bash
bash reproduce.sh
```

which runs, in order:

```bash
python dataset/normalize_kfold_centered.py     # model input, if data/ does not have it yet
cd ConvTransformer
python predict.py                  # predictions of the ten trained models -> results/v_kfold_predictions.csv
python plot_predictions.py         # true vs predicted speed (training, validation, test)
python velocity_error_bins.py      # error as a function of speed: figure and table
cd ../no_ml
python fit_all.py --workers 8      # pulse fits of all impacts -> results/fits.csv
python rise_time_plot.py           # rise-time calibration curve and power law
python qi_qt_plot.py               # QI/QT calibration
python compare_with_ml.py          # traditional estimators vs the model on the same impacts
cd ..
python dataset/histograms.py       # dataset figure
python make_paper_figures.py       # baseline fits and speed comparison figures
```

The figures of the paper are written to `figures/` (dataset, baseline fits, speed comparison) and
`ConvTransformer/results/` (error as a function of speed). The numbers of the paper's tables are in
`no_ml/results/comparison_with_ml.csv` and `ConvTransformer/results/velocity_error_bins.csv`, and
every script prints the numbers it computes. The predictions, fits and results of the paper are
included, so the plotting steps also run without the data. The model reaches a test RMSE of
5.14 km/s, a Spearman correlation of 0.84 and an error factor of 1.40.

## Option 2: train the models

```bash
cd ConvTransformer
bash train_all_folds.sh            # trains the ten folds -> models_retrained/, results_retrained/
cd ../no_ml
python compare_with_ml.py --predictions ../ConvTransformer/results_retrained/v_kfold_predictions.csv
```

`train_all_folds.sh` trains one model per fold with the settings of the paper and plots its
predictions. Each fold takes about 40 minutes on one GPU and needs ~32 GB of memory; on a Slurm
cluster, submit it with `sbatch --gres=gpu:1 --mem=48G --time=12:00:00 train_all_folds.sh`. The
models and predictions of the paper are left untouched. Training on a GPU is not bit-for-bit
deterministic, so retrained models give slightly different numbers.

## Citation

If you use this code, please cite the paper (Kasapis et al., in preparation) and the archived version
of the code on Zenodo (DOI to be added). GitHub's "Cite this repository" button gives the citation of
the code.

## License

The code is released under the MIT license (`LICENSE`). The dataset on Zenodo is released under the
Creative Commons Attribution 4.0 license (CC BY 4.0).
