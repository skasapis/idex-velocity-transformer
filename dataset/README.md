# Dataset: from the scope recordings to the HDF5 files

The analyses read four HDF5 files from `../data/`. The three `_centered` files can be downloaded from
Zenodo (see `../README.md`), and the fourth, `normalized_kfold_centered.h5`, is built from them with
`python normalize_kfold_centered.py` (step 3 below, ~15 minutes). This folder contains the code that
builds all of them from the raw LeCroy oscilloscope recordings of the 2025 IDEX engineering-model
calibration campaign at the dust accelerator.

## Input

A folder (`--lab-dir`) with

- `raw_data/<run>/C<channel>--<stamp>--<event>.trc`: one LeCroy `.trc` file per scope channel and
  impact, for the ten runs `2025_01_23_run0`-`run3`, `2025_01_27_run0`-`run1`, `2025_01_28_run0`-`run1`,
  `2025_01_29_run0` and `2025_02_04_run0`. Channels C3-C8 are the six IDEX signals (C3-C5 time-of-flight at
  low, medium and high gain, C6 ion grid, C7 target low gain, C8 target high gain); the sample interval is
  0.8 ns.
- `truth_data/<run>_filtered.csv`: the accelerator's reference speed and mass of each impact
  (columns `event_num`, `mass_kg`, `velocity_m_s`).

`readTrcDoner.py` reads the `.trc` files (M. Betz, MIT license).

## Steps

```bash
python create_dataset.py --lab-dir /path/to/lab_data            # -> ../data/{train,val,test}.h5
python create_dataset_centered.py --lab-dir /path/to/lab_data   # -> ../data/{train,val,test}_centered.h5
python normalize_kfold_centered.py                              # -> ../data/normalized_kfold_centered.h5
python histograms.py                                            # -> ../figures/histograms.png/.pdf
python plot_waveforms.py                                        # -> ../figures/waveforms.png/.pdf
```

1. `create_dataset.py` collects the impacts that have a reference speed and all six channels (4146)
   and splits them 80/10/10 into train, validation and test, stratified over speed (seed 42). Ten
   impacts of run `2025_01_27_run1` have one truncated `.trc` file each and are skipped when the files
   are written, which leaves 4136 impacts (3306 / 415 / 415). The split only organizes the files; the
   analyses use all 4136 impacts with the ten folds of step 3.
2. `create_dataset_centered.py` crops every record to the window −227 to +248 µs around its own
   trigger (593750 samples). The runs were recorded with different scope windows, so this puts the
   impact at the same sample index in every record. The `_centered` files are used by the traditional
   estimators (`../no_ml`) and by step 3; the uncentered files of step 1 are no longer needed after it.
3. `normalize_kfold_centered.py` writes the input of the ConvTransformer: the waveforms after
   sign(x)·log(1 + |x|) (float16), ln(speed) and ln(mass), and the ten folds. Fold k tests on the
   k-th tenth of the impacts, validates on the next tenth and trains on the other eight; the tenths
   are stratified over speed, mass and composition (seed 42). The per-channel mean and standard
   deviation of each fold's training impacts are stored with the fold.
4. `histograms.py` draws the distributions of speed, mass and particle material (the paper's
   dataset figure).
5. `plot_waveforms.py` draws the six waveforms of one impact from -5 to +20 us around the trigger
   (default: run `2025_01_28_run1`, event 398, 17.4 km/s), in volts and in the normalized units of
   the model input (the paper's appendix figure). Other impacts can be chosen with `--run` and
   `--event`.

## Output files

| File | Size | Content |
|---|---|---|
| `{train,val,test}_centered.h5` | 11.6, 1.5, 1.5 GB | `waveforms/C3`-`C8` (volts, float32, impacts × 593750), `targets/v` (m/s), `targets/mass` (kg), `targets/composition`, `metadata/run`, `metadata/event_num` |
| `normalized_kfold_centered.h5` | 12.9 GB | `waveforms` (impacts × 6 × 593750, float16), `targets` (ln v, ln mass, composition), `folds/k1`-`k10` (indices and normalization), `metadata` |

The waveform datasets carry the time axis as attributes `horiz_interval_s` (0.8 ns) and
`horiz_offset_s` (−227 µs). `composition` is a run label (1 for `2025_02_04_run0`, the Pt-coated
olivine run; 0 for the iron runs of January 2025), not a measured quantity.
