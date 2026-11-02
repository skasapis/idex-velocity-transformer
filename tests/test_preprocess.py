"""Integration test of dataset/normalize_kfold_centered.py on tiny synthetic centered files."""

import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import xarray as xr

SCRIPT = Path(__file__).resolve().parents[1] / "dataset" / "normalize_kfold_centered.py"


def test_normalize_kfold_centered(tmp_path):
    n = 90
    rng = np.random.default_rng(0)
    # amplitudes from 1 mV to 3 V, so the signed log bends the largest values
    volts = (10 ** rng.uniform(-3, 0.5, (n, 6, 1)) * rng.normal(size=(n, 6, 1000))).astype(np.float32)
    impacts = xr.Dataset({
        "v": ("impact", rng.uniform(1e3, 80e3, n)),
        "mass": ("impact", 10 ** rng.uniform(-18, -15, n)),
        "composition": ("impact", (rng.random(n) < 0.2).astype(np.int8)),
        "run": ("impact", np.array(["run0"] * n, dtype=object)),
        "event_num": ("impact", np.arange(n)),
    })
    for split, rows in [("train", slice(0, 70)), ("val", slice(70, 80)), ("test", slice(80, 90))]:
        xr.DataTree.from_dict({
            "/": xr.Dataset(attrs={"t0_index": 0}),
            "/waveforms": xr.Dataset({f"C{3 + i}": (("impact", "sample"), volts[rows, i]) for i in range(6)}),
            "/targets": impacts[["v", "mass", "composition"]].isel(impact=rows),
            "/metadata": impacts[["run", "event_num"]].isel(impact=rows),
        }).to_netcdf(tmp_path / f"{split}_centered.h5", engine="h5netcdf")

    r = subprocess.run([sys.executable, SCRIPT, "--data-dir", tmp_path], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

    x = np.sign(volts) * np.log1p(np.abs(volts))
    ln_v = np.log(impacts.v.values)
    with h5py.File(tmp_path / "normalized_kfold_centered.h5") as f:
        np.testing.assert_allclose(f["waveforms"][:], x, rtol=1e-3, atol=1e-7)
        np.testing.assert_allclose(f["targets"][:, 0], ln_v, rtol=1e-6)

        folds = [f[f"folds/k{k}"] for k in range(1, 11)]
        tested = np.concatenate([fold["test_indices"][:] for fold in folds])
        np.testing.assert_array_equal(np.sort(tested), np.arange(n))
        for fold in folds:
            train = fold["train_indices"][:]
            used = np.concatenate([train, fold["val_indices"][:], fold["test_indices"][:]])
            np.testing.assert_array_equal(np.sort(used), np.arange(n))

            # normalization statistics come from the training impacts only
            np.testing.assert_allclose(fold["x_mean"][:, 0], x[train].mean(axis=(0, 2), dtype=np.float64), rtol=1e-5)
            np.testing.assert_allclose(fold["x_std"][:, 0], x[train].std(axis=(0, 2), dtype=np.float64), rtol=1e-5)
            np.testing.assert_allclose([fold["y_mean"][0], fold["y_std"][0]],
                                       [ln_v[train].mean(), ln_v[train].std()], rtol=1e-5)
