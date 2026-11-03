"""Tests of the traditional speed estimators in no_ml/ against the IDEX pipeline they follow
(imap_processing/idex/idex_l2a.py). Each test mirrors a test of
imap_processing/tests/idex/test_idex_l2a.py, with its inputs and expected values.

Links are to imap_processing commit c17f5ea:
https://github.com/IMAP-Science-Operations-Center/imap_processing/blob/c17f5ea6ef5e26fc6032ad1e640160b29069a09e/imap_processing/idex/idex_l2a.py
"""

import fit_all
import numpy as np
import pytest
import qi_qt_plot
import rise_time_plot


def test_pulse_fit_recovers_rise_time_and_amplitude(monkeypatch):
    """Mirrors test_estimate_dust_mass_no_noise_removal: a noise-free pulse with the pipeline's
    test parameters and time axis is fitted back exactly.
    https://github.com/IMAP-Science-Operations-Center/imap_processing/blob/c17f5ea6ef5e26fc6032ad1e640160b29069a09e/imap_processing/tests/idex/test_idex_l2a.py#L647-L680
    """
    # the pipeline test has only 512 samples, so fit all of them
    monkeypatch.setattr(fit_all, 'FIT_STRIDE', 1)
    time_us = np.linspace(-60.0, 126.03 + 60.0, 512)
    signal = fit_all.pulse(time_us, 0.0, 1.0, 10.0, 0.371, 0.371)

    fit = fit_all.fit_waveform(time_us, signal, ion_grid=False)

    assert fit['ok']
    assert fit['rise_time_us'] == pytest.approx(0.371, rel=1e-6)
    # with rise_time == discharge_time the peak is at tau ln 2, where the pulse is 10 * 1/2 * 1/2
    assert fit['sig_amp'] == pytest.approx(2.5, rel=1e-6)


def test_rise_time_curve_and_inversion():
    """Mirrors test_log_smooth_powerlaw_yield_curve_at_10_km_s and
    test_invert_rise_time_to_velocity_at_10_km_s.
    https://github.com/IMAP-Science-Operations-Center/imap_processing/blob/c17f5ea6ef5e26fc6032ad1e640160b29069a09e/imap_processing/tests/idex/test_idex_l2a.py#L453-L460
    https://github.com/IMAP-Science-Operations-Center/imap_processing/blob/c17f5ea6ef5e26fc6032ad1e640160b29069a09e/imap_processing/tests/idex/test_idex_l2a.py#L463-L473
    """
    # pipeline yield parameters give a yield of 755 at 10 km/s
    yield_params = (0.06, 2.8, 5.9, 4.1, 13.0, 22.7, 8.2)
    assert 10 ** rise_time_plot.log_smooth_powerlaw(1.0, *yield_params) == pytest.approx(755.0, rel=1e-3)

    # the rise time of the published curve (Table 2.4) at 10 km/s inverts back to 10 km/s
    t_rise_params = (1.27, -0.2, -2.1, -0.37, 5.3, 13.3, 13.3)
    t_rise = 10 ** rise_time_plot.log_smooth_powerlaw(1.0, *t_rise_params)
    assert rise_time_plot.predict_speed(t_rise, t_rise_params) == pytest.approx(10.0, rel=1e-12)


def test_qi_qt_speed(monkeypatch):
    """Mirrors test_ion_grid_velocity_range_is_inclusive: a 2% charge ratio gives
    55 * 2^-3.2 + 1.5 km/s with the published constants.
    https://github.com/IMAP-Science-Operations-Center/imap_processing/blob/c17f5ea6ef5e26fc6032ad1e640160b29069a09e/imap_processing/tests/idex/test_idex_l2a.py#L546-L561
    """
    monkeypatch.setattr(qi_qt_plot, 'C', 55.0)
    # volt amplitudes whose charges (Q = V / gain) are in a 2% ratio
    amp_qth = 1.0
    amp_qig = 0.02 * amp_qth * qi_qt_plot.GAIN_QIG / qi_qt_plot.GAIN_QTH
    row = dict(qig_ok='True', qth_ok='True', qig_sig_amp=str(amp_qig), qth_sig_amp=str(amp_qth),
               true_v_kms='10.0', run='run0', event_num='0')

    ratio, _, _ = qi_qt_plot.qi_qt_percent([row])

    assert ratio == pytest.approx([2.0])
    assert qi_qt_plot.speed(ratio) == pytest.approx([55.0 * 2.0 ** -3.2 + 1.5])
