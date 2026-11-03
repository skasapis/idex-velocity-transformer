"""Integration test of dataset/normalize_kfold_centered.py on tiny synthetic centered files."""

import sys

import h5py
import normalize_kfold_centered
import numpy as np
import xarray as xr


def test_normalize_kfold_centered(tmp_path, monkeypatch):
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

    monkeypatch.setattr(sys, "argv", ["", "--data-dir", str(tmp_path)])
    normalize_kfold_centered.main()

    with h5py.File(tmp_path / "normalized_kfold_centered.h5") as f:
        # paper Sec. 4.1: "The waveform amplitudes, recorded in volts, are then transformed
        # with a signed logarithm, x̃ = sign(x) ln(1 + |x|)"
        x = np.sign(volts) * np.log1p(np.abs(volts))
        # stored waveforms are the signed log of the input volts
        np.testing.assert_allclose(f["waveforms"][:], x, rtol=1e-3, atol=1e-7)

        # paper Sec. 4.1: "The target during training is the natural logarithm of the reference speed"
        ln_v = np.log(impacts.v.values)
        # first target column is ln of the speed in m/s
        np.testing.assert_allclose(f["targets"][:, 0], ln_v, rtol=1e-6)

        # paper Sec. 4.1: "we evaluate the model with 10-fold cross-validation, so that every
        # impact is used for testing exactly once"
        folds = [f[f"folds/k{k}"] for k in range(1, 11)]
        tested = np.concatenate([fold["test_indices"][:] for fold in folds])
        # the ten test sets together hold every impact exactly once
        np.testing.assert_array_equal(np.sort(tested), np.arange(n))
        for fold in folds:
            # paper Sec. 4.1: "fold k serves as the test set, fold k + 1 (cyclically) as the
            # validation set, and the remaining eight folds as the training set"
            train = fold["train_indices"][:]

            # take all the indices, put them in one array, and then ensure they all occur once only
            used = np.concatenate([train, fold["val_indices"][:], fold["test_indices"][:]])
            np.testing.assert_array_equal(np.sort(used), np.arange(n))

            # paper Sec. 4.1: "Each channel is normalized to zero mean and unit variance, using the
            # mean and standard deviation computed over all samples of that channel in the training
            # events dataset."
            # ensure the x_mean values match
            np.testing.assert_allclose(fold["x_mean"][:, 0], x[train].mean(axis=(0, 2), dtype=np.float64), rtol=1e-5)
            # ensure the x_std values match
            np.testing.assert_allclose(fold["x_std"][:, 0], x[train].std(axis=(0, 2), dtype=np.float64), rtol=1e-5)

            # paper Sec. 4.1: "ln v, which is likewise standardized with the mean and standard
            # deviation of the training events"
            # ensure the y_mean and y_std values match
            np.testing.assert_allclose([fold["y_mean"][0], fold["y_std"][0]],
                                       [ln_v[train].mean(), ln_v[train].std()], rtol=1e-5)
