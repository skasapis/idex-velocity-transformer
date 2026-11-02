"""End-to-end test of ConvTransformer/train.py on a tiny synthetic k-fold HDF5 file."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

TRAIN = Path(__file__).resolve().parents[1] / "ConvTransformer" / "train.py"
N, L = 200, 5000
# ln(v) = const + SIGNAL * s + NOISE * eps
# a MSE for non-training data below ~NOISE**2 would be suspicious
SIGNAL, NOISE = 0.8, 0.4

needs_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()),
    reason="GPU required")


@pytest.fixture
def tiny_dataset():
    rng = np.random.default_rng(0)
    idx = rng.permutation(N)
    splits = {"test": np.sort(idx[:20]), "val": np.sort(idx[20:40]), "train": np.sort(idx[40:])}

    s = rng.normal(size=N)
    waveforms = s[:, None, None] + rng.normal(size=(N, 6, L))

    # values the model is trained to predict
    # only including ln(v in m/s) here because train.py
    # does not use the ln(mass) and composition columns
    ln_v = np.log(15e3) + SIGNAL * s + NOISE * rng.normal(size=N)
    targets = xr.DataArray(ln_v[:, None].astype(np.float32),
                           dims=("impact", "target"), coords={"target": ["ln_v"]})
    train_targets = targets.isel(impact=splits["train"])

    return xr.DataTree.from_dict({
        "/": xr.Dataset({
            "waveforms": (("impact", "channel", "sample"), waveforms.astype(np.float16)),
            "targets": targets,
        }),
        "/metadata": xr.Dataset({
            "event_num": ("impact", np.arange(N)),
            "run": ("impact", np.array([f"run{i % 3}" for i in range(N)], dtype=object)),
        }),
        "/folds/k1": xr.Dataset({
            **{f"{name}_indices": (f"n_{name}", ix.astype(np.int32)) for name, ix in splits.items()},
            "x_mean": ("channel", np.zeros(6, np.float32)),
            "x_std": ("channel", np.ones(6, np.float32)),
            "y_mean": train_targets.mean("impact"),
            "y_std": train_targets.std("impact"),
        }),
    })


@needs_gpu
def test_end_to_end(tmp_path, tiny_dataset):
    tree = tiny_dataset
    data = tmp_path / "tiny.h5"
    tree.to_netcdf(data, engine="h5netcdf")
    speed = np.exp(tree["targets"].sel(target="ln_v").values)
    splits = {s: tree[f"folds/k1/{s}_indices"].values for s in ("train", "val", "test")}

    r = subprocess.run(
        [sys.executable, str(TRAIN), "--fold", "1", "--epochs", "30", "--batch_size", "8",
         "--stem_channels", "4", "8", "8", "16", "--d_model", "16", "--nhead", "2",
         "--num_layers", "1", "--dim_feedforward", "32",
         "--data_dir", str(data.parent), "--dataset", data.name,
         "--out_dir", str(tmp_path / "out"), "--models_dir", str(tmp_path / "models"),
         "--weighting_mode", "sampler"],
        capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr

    ckpts = list((tmp_path / "models").glob("*.pt"))
    assert len(ckpts) == 1

    with open(tmp_path / "out" / "v_kfold_predictions.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N
    for split, ix in splits.items():
        got = [row for row in rows if row["split"] == split]
        # rows must line up with the HDF5 order, and de-normalization must round-trip to km/s
        assert [int(row["event_num"]) for row in got] == list(ix)
        np.testing.assert_allclose([float(row["true_velocity_km_s"]) for row in got],
                                   speed[ix] * 1e-3, rtol=1e-4)
        pred = np.array([float(row["pred_velocity_km_s"]) for row in got])
        assert np.isfinite(pred).all()

        mse = np.mean((np.log(pred * 1e3) - np.log(speed[ix])) ** 2)
        if split == "train":
            # predicting the mean would give SIGNAL**2 + NOISE**2
            # ensure it's better than that by at least 2x
            assert mse < 0.5 * (SIGNAL**2 + NOISE**2)
        else:
            # would be indicative of test data being used in the training data otherwise
            assert mse > 0.5 * NOISE**2
