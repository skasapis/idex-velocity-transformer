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

The ten trained models of the paper are in `ConvTransformer/models/`.
Using the already-trained models, a script is provided to reproduce the results of the paper.
It is recommended to run it with a GPU.
This step could take about 20 minutes with a GPU (CUDA or MPS), and prohibitively long on a CPU.
From the root of the repository, run:
```shell
bash reproduce.sh
```

### Re-training the models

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
