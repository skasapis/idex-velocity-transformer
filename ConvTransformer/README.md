# ConvTransformer speed model

A convolutional transformer that predicts the impact speed from the full waveforms of the six IDEX
channels, trained and evaluated with ten-fold cross-validation.

| File | Purpose |
|---|---|
| `train.py` | Train and test one fold; the defaults are the settings of the paper |
| `train_all_folds.sh` | Train all ten folds and plot their predictions (Option 2) |
| `predict.py` | Predict every impact with the ten trained models, without training (Option 1) |
| `plot_predictions.py` | True vs predicted speed for the training, validation and test predictions |
| `velocity_error_bins.py` | Error as a function of the true speed (the paper's error-per-speed figure and table) |
| `models/` | The ten trained models of the paper, one per fold |
| `results/` | Their predictions (`v_kfold_predictions.csv`) and the figures |

All scripts read `../data/normalized_kfold_centered.h5`, which `python ../dataset/normalize_kfold_centered.py`
builds from the three downloaded HDF5 files (~15 minutes; see `../README.md`); pass `--data_dir` to
use another folder.

## Reproduce the predictions of the paper

```bash
python predict.py                 # -> results/v_kfold_predictions.csv
python plot_predictions.py        # -> results/v_kfold_hist2d_paper.png/.pdf
python velocity_error_bins.py     # -> results/velocity_error_bins.png/.pdf/.csv
```

`predict.py` reads the waveforms of all 4136 impacts once (~30 GB in memory; ~2 minutes) and runs the model of
each fold on that fold's training, validation and test impacts. It uses a GPU if one is available and
otherwise runs on the CPU, more slowly. On one GPU it takes about 5 minutes and reproduces
`results/v_kfold_predictions.csv` to within 10⁻⁴ (relative); GPU arithmetic is not bit-for-bit
reproducible.

## Train the models

```bash
bash train_all_folds.sh           # -> models_retrained/, results_retrained/
```

or one fold at a time with `python train.py --fold 3`. Training needs a CUDA GPU and ~32 GB of
memory, and takes about 40 minutes per fold, half of which is loading the data. It writes to
`models_retrained/` and `results_retrained/`, so the models and predictions of the paper are left
untouched. `python train.py --help` lists the hyperparameters.

## Model and training

- **Input.** The six channels C3-C8 of each impact (593750 samples, −227 to +248 µs around the
  trigger), after sign(x)·log(1 + |x|) and a per-channel z-score with the statistics of the fold's
  training impacts.
- **Target.** ln(speed), z-scored the same way.
- **Architecture.** Five strided 1-D convolutions (kernels 11, 11, 11, 11, 5; strides 5, 5, 5, 5, 2;
  channels 32, 64, 128, 128, 128, each with batch normalization and GELU) turn a record into a
  sequence of tokens. Sinusoidal positional encoding, four transformer encoder layers (model width
  128, 8 heads, feed-forward width 256, dropout 0.1), mean pooling and a two-layer head follow.
  916,577 parameters.
- **Training.** Adam (learning rate 3·10⁻⁴, weight decay 10⁻⁴), batch size 16, mean squared error,
  learning rate halved after 15 epochs without improvement, at most 300 epochs, stopped after
  50 epochs without improvement of the validation loss; the checkpoint with the lowest validation
  loss is kept. Speeds below ~10 km/s are rare, so training batches are drawn with weights inversely
  proportional to the smoothed density of the training speeds (`--weighting_mode sampler`). Seed 1.
- **Folds.** Fold k tests on the k-th tenth of the impacts, validates on the next tenth and trains on
  the other eight. Every impact is therefore a test impact once, a validation impact once and a
  training impact eight times.

## Predictions file

`results/v_kfold_predictions.csv` has one row per fold, split and impact: `fold`, `seed`, `split`
(`train`, `val`, `test`), `run`, `event_num`, `sample_idx`, `true_velocity_km_s`,
`pred_velocity_km_s`, `error_km_s`. The `test` rows are the out-of-fold predictions reported in the
paper.
