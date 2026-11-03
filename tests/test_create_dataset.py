"""Test of dataset/create_dataset.py and create_dataset_centered.py on synthetic LeCroy .trc files."""

import struct
import sys
from itertools import product

import create_dataset
import create_dataset_centered
import h5py
import numpy as np
import xarray as xr


def test_waveforms_are_centered_and_paired_with_their_speed(tmp_path, monkeypatch):
    """Tests that the .trc files are processed as described in the paper.
    
    Paper Sec. 4.1: "The EM measurements were recorded with different oscilloscope settings in
    different runs: the records of the January 27–29 runs contain 625,002 samples, while those of the
    other runs contain 1,250,002 samples, and the time of the impact within the record also differs
    between runs. [...] We therefore crop every channel to a common window from −227 to +248 µs
    around the trigger time of its own event, so that each waveform contains 593,750 samples and the
    impact occurs at the same sample index for every event."

    The values were validated visually by the IDEX team on the actual TRC files.
    More thorough validation of the processing pending in a future study that cares more about the exact amplitudes.
    This test uses a toy model somewhat similar to the real data invented by Claude Code:

    1. Write LeCroy .trc files for two runs that mix every record setting found in the real data:
       625,002 samples with the trigger 227 µs in, and 1,250,002 samples with it 696, 750 or
       752 µs in. The paper does not give the trigger times; they are the HORIZ_OFFSET values
       stored in the real data. Both runs use event numbers 0-4, so speeds must be matched by run
       and event.
    2. Make every channel look roughly like the real data: a baseline, then on the time-of-flight
       channels (C3-C5) a sharp peak at the impact followed by ion peaks, and on the ion grid and
       target channels (C6-C8) the IDEX pulse with the rise time of the impact's speed. Samples are
       stored as whole counts of the real data's vertical resolution.
    3. Run create_dataset.py and create_dataset_centered.py.
    4. Check that every impact appears in exactly one split, that each row's targets and source
       HORIZ_OFFSETs are the ground truth of its run and event, and that every output waveform is
       its impact's signal on the paper's −227 to +248 µs window, within half a count.
    """
    runs = xr.Dataset(
        {
            "trigger_us": (("run", "event_num"), [[227, 752, 750, 696, 227],
                                                   [752, 227, 696, 750, 752]]),
            "length": (("run", "event_num"), [[625_002, 1_250_002, 1_250_002, 1_250_002, 625_002],
                                               [1_250_002, 625_002, 1_250_002, 1_250_002, 1_250_002]]),
            "mass_kg": 1e-15,
            "velocity_m_s": (("run", "event_num"), [[21300.0, 18700.0, 25100.0, 19900.0, 30400.0],
                                                     [4100.0, 9700.0, 2600.0, 5300.0, 3300.0]]),
            # rise time of the IDEX calibration curve (no_ml/rise_time_plot.py) at each speed
            "rise_time_us": (("run", "event_num"), [[1.28, 1.43, 1.18, 1.34, 1.10],
                                                     [19.29, 5.17, 21.23, 16.68, 20.24]]),
            "charge_pC": (("run", "event_num"), [[0.021, 0.034, 0.017, 0.028, 0.012],
                                                  [0.039, 0.015, 0.031, 0.024, 0.010]]),
        },
        coords={"run": ["run0", "run1"], "event_num": range(5)},
    )

    # per channel, roughly as in the real data: vertical resolution (V per count), baseline (V), and
    # volts per pC of target charge (C8 uses the target high-gain amplifier's 0.371 V/pC)
    channels = {3: (4e-5, 0.001, 0.08), 4: (4e-4, 0.005, 1.0), 5: (4e-4, 0.003, 30.0),  # TOF low/mid/high gain
                6: (4e-4, 0.009, 0.33), 7: (4e-5, -0.001, 0.12), 8: (4e-4, -0.011, 0.371)}  # ion grid, target low/high gain
    # time-of-flight peaks of the real data: (µs after the impact, height relative to the first),
    # each 40 ns wide (FWHM)
    tof_peaks = [(0.03, 1.0), (3.65, 0.4), (4.43, 0.4), (9.50, 0.5)]

    def signal(t_us, ch, e):
        """Volts on channel ch of impact e at t_us µs after the impact."""
        _, baseline, volts_per_pC = channels[ch]
        a = volts_per_pC * float(e.charge_pC)
        if ch <= 5:
            return baseline + a * sum(h * np.exp(-0.5 * ((t_us - t) / 0.017) ** 2) for t, h in tof_peaks)
        # IDEX pulse model (no_ml/fit_all.py) with a 37.1 µs discharge time
        t = np.maximum(t_us, 0)
        return baseline + a * (1 - np.exp(-t / float(e.rise_time_us))) * np.exp(-t / 37.1)

    def write_trc(path, volts, n_pre, gain):
        # minimal LECROY_2_3 file: a 346-byte WAVEDESC block at the byte offsets of LeCroy's
        # template (fields not set here stay 0), followed by the samples as int16 counts
        dt = 8e-10
        desc = bytearray(346)
        desc[:8] = b"WAVEDESC"
        desc[16:26] = b"LECROY_2_3"
        struct.pack_into("<HHl", desc, 32, 1, 1, len(desc))  # int16 samples, little-endian, descriptor length
        counts = np.round(volts / gain).astype("<i2")
        struct.pack_into("<l", desc, 60, counts.nbytes)  # WAVE_ARRAY_1 length in bytes
        struct.pack_into("<f", desc, 156, gain)  # VERTICAL_GAIN, volts per count
        struct.pack_into("<fd", desc, 176, dt, -n_pre * dt)  # HORIZ_INTERVAL; HORIZ_OFFSET, first sample relative to the trigger
        path.write_bytes(bytes(desc) + counts.tobytes())

    # fake lab folder: truth_data/<run>_filtered.csv with each run's reference speeds, and a
    # raw_data/<run>/C<ch>--<stamp>--<event>.trc file per channel and impact
    (tmp_path / "truth_data").mkdir()
    for run in runs.run.values:
        r = runs.sel(run=run, drop=True)
        r[["mass_kg", "velocity_m_s"]].to_dataframe().to_csv(tmp_path / "truth_data" / f"{run}_filtered.csv")
        (tmp_path / "raw_data" / run).mkdir(parents=True)
        for event, ch in product(runs.event_num.values, range(3, 9)):
            e = r.sel(event_num=event)
            n_pre = int(e.trigger_us) * 1250  # 1250 samples per µs at 1.25 GS/s
            volts = signal((np.arange(int(e.length)) - n_pre) * 0.8e-3, ch, e)
            write_trc(tmp_path / "raw_data" / run / f"C{ch}--STAMP--{event:05d}.trc", volts, n_pre, channels[ch][0])

    data = tmp_path / "data"
    monkeypatch.setattr(sys, "argv", ["", "--lab-dir", str(tmp_path), "--out-dir", str(data)])
    create_dataset.main()
    monkeypatch.setattr(sys, "argv", ["", "--lab-dir", str(tmp_path), "--data-dir", str(data)])
    create_dataset_centered.main()

    # time of each sample relative to the impact, in µs: samples are 0.8 ns apart (1.25 GS/s,
    # paper Sec. 2), so 593,750 of them run from −227 µs to just under +248 µs
    t_us = (np.arange(593_750) - 283_750) * 0.8e-3
    rows = []
    for split in ("train", "val", "test"):
        with h5py.File(data / f"{split}_centered.h5") as f:
            run, event_num = f["metadata/run"].asstr()[:], f["metadata/event_num"][:]
            rows += zip(run, event_num)
            # ground truth of each row, looked up by its run and event number
            truth = runs.sel(run=xr.DataArray(run, dims="row"), event_num=xr.DataArray(event_num, dims="row"))
            np.testing.assert_array_equal(f["targets/v"][:], truth.velocity_m_s)
            np.testing.assert_array_equal(f["targets/mass"][:], truth.mass_kg)
            np.testing.assert_array_equal(f["targets/composition"][:], 0)  # neither run is the composition run
            # every channel's original HORIZ_OFFSET is minus its trigger time
            np.testing.assert_allclose(f["metadata/source_horiz_offset_s"][:],
                                       np.repeat(-truth.trigger_us.values[:, None] * 1e-6, 6, axis=1), rtol=1e-12)
            for ch in range(3, 9):
                volts = f[f"waveforms/C{ch}"][:]
                expected = np.stack([signal(t_us, ch, truth.isel(row=i)) for i in range(len(run))])
                # the .trc files store whole counts, so each sample can be off by half a count
                np.testing.assert_allclose(volts, expected, rtol=1e-6, atol=channels[ch][0] / 2)
    # each impact ends up in exactly one split
    assert sorted(rows) == list(product(runs.run.values, runs.event_num.values))
