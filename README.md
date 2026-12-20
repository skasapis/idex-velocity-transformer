# IDEX impact speeds with machine learning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25451117.svg)](https://doi.org/10.5281/zenodo.25451117)

## Reproducibility Steps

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

The ten trained models of the paper are in `ConvTransformer/models/`.
Using the already-trained models, a script is provided to reproduce the results of the paper.
It is recommended to run it with a GPU.
This step could take about 20 minutes with a GPU (CUDA or MPS), and prohibitively long on a CPU.
From the root of the repository, run:
```shell
bash reproduce.sh
```

To re-train the models from scratch:
```bash
bash ConvTransformer/train_all_folds.sh
# trains the ten folds -> ConvTransformer/models_retrained/, ConvTransformer/results_retrained/
```

Note that this takes ~400 minutes on a GPU.
`train_all_folds.sh` trains one model per fold with the settings used for the paper and plots its
predictions.
Each fold takes about 40 minutes on one GPU and needs ~32 GB of memory.
On a Slurm-powered cluster, submit it from `ConvTransformer/` with something like `sbatch --gres=gpu:1 --mem=48G --time=12:00:00 train_all_folds.sh`.
Training on a GPU is not deterministic, so retrained models give slightly different numbers.
To compare the retrained models with the models used for the paper results, print the scores of both from their
saved predictions:
```bash
# models used for the paper results
uv run ConvTransformer/plot_predictions.py --out_dir results          

# retrained models
uv run ConvTransformer/plot_predictions.py --out_dir results_retrained
```

## Test Suites

A reproducible test suite can be found in `tests/`. To run it:
```bash
uv run pytest
```

## Citation

If you use this code, please cite the paper (Kasapis et al., submitted) and the archived version
of the code on Zenodo: v1.0.0, the version used in the paper, is
[doi:10.5281/zenodo.25451117](https://doi.org/10.5281/zenodo.25451117), and
[doi:10.5281/zenodo.25451116](https://doi.org/10.5281/zenodo.25451116) always resolves to the latest
version. GitHub's "Cite this repository" button gives the citation of the code.

## License

The code is released under the MIT license (`LICENSE`). The dataset on Zenodo is released under the
Creative Commons Attribution 4.0 license (CC BY 4.0).
