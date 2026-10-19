"""Step 2 of the dataset: impact-centered train / validation / test files.

The runs were recorded with different scope windows (625002 samples from -227 us for
2025_01_27..29, 1250002 samples from -750/-752 us for 2025_01_23 and 2025_02_04), so in the
files of create_dataset.py the impact (t = 0, the scope trigger) lies at a different sample
index in different runs. This script re-reads every impact from the raw .trc files and crops
each channel to the common window -227 to +248 us around its own trigger (593750 samples at
0.8 ns), so t = 0 is at the same index for every impact.

The impacts, their split, their order and the reference speeds and masses are taken from
<data-dir>/{train,val,test}.h5 (create_dataset.py); the output is
<data-dir>/{train,val,test}_centered.h5, which all analyses use.

Usage: python create_dataset_centered.py --lab-dir /path/to/lab_data [--data-dir ../data]
"""

import argparse
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from readTrcDoner import Trc  # noqa: E402  LeCroy .trc reader

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(HERE), 'data')

REQUIRED_CHANNELS = [3, 4, 5, 6, 7, 8]
COMPOSITION_RUN = '2025_02_04_run0'
SPLITS = ['train', 'val', 'test']

# Common window relative to impact (t=0). Limited by the shortest pre-trigger
# (old runs, 227 us) and the shortest post-trigger (-752 us runs, 248 us) among
# all events in the dataset.
SAMPLE_INTERVAL_S = 8e-10
N_PRE = 283750   # samples before t=0  -> window starts at -227 us
N_POST = 310000  # samples from t=0 on -> window ends at +248 us
N_SAMPLES = N_PRE + N_POST  # 593750 = 475 us


def get_date_stamp(run_dir):
    """Return the stamp embedded in the run's C#--STAMP--#####.trc files."""
    stamps = set()
    for filename in os.listdir(run_dir):
        if filename.endswith('.trc'):
            parts = filename.split('--')
            if len(parts) == 3:
                stamps.add(parts[1])
    if len(stamps) != 1:
        return None
    return stamps.pop()


def trc_filename(channel, stamp, event_num):
    return f'C{channel}--{stamp}--{event_num:05d}.trc'


def load_split_events(split_name, data_dir, raw_data_dir):
    """Read event list and targets from the existing (uncentered) split file."""
    path = os.path.join(data_dir, f'{split_name}.h5')
    with h5py.File(path, 'r') as hdf5_file:
        runs = hdf5_file['metadata/run'].asstr()[:]
        event_nums = hdf5_file['metadata/event_num'][:]
        velocities = hdf5_file['targets/v'][:]
        masses = hdf5_file['targets/mass'][:]
        compositions = hdf5_file['targets/composition'][:]

    stamps = {}
    events = []
    for run, event_num, v, mass, composition in zip(
        runs, event_nums, velocities, masses, compositions
    ):
        if run not in stamps:
            stamps[run] = get_date_stamp(os.path.join(raw_data_dir, run))
            if stamps[run] is None:
                raise RuntimeError(f'[{run}] expected exactly one TRC filename stamp')
        events.append({
            'run': run,
            'event_num': int(event_num),
            'v': float(v),
            'mass': float(mass),
            'composition': int(composition),
            'waveform_paths': {
                channel: os.path.join(
                    raw_data_dir, run, trc_filename(channel, stamps[run], int(event_num))
                )
                for channel in REQUIRED_CHANNELS
            },
        })
    return events


def center_crop(waveform, metadata, event, channel):
    """Crop one channel to [-N_PRE, +N_POST) samples around its trigger time."""
    dt = metadata['HORIZ_INTERVAL']
    if abs(dt - SAMPLE_INTERVAL_S) > 1e-15:
        raise ValueError(
            f"[{event['run']}] event {event['event_num']:05d} C{channel}: "
            f'sample interval {dt} != {SAMPLE_INTERVAL_S}'
        )
    t0_index = int(round(-metadata['HORIZ_OFFSET'] / dt))
    start = t0_index - N_PRE
    end = t0_index + N_POST
    if start < 0 or end > len(waveform):
        raise ValueError(
            f"[{event['run']}] event {event['event_num']:05d} C{channel}: "
            f'window [{start}, {end}) outside record of {len(waveform)} samples'
        )
    return waveform[start:end]


def write_hdf5(path, events):
    temporary_path = f'{path}.tmp'
    trc_reader = Trc()
    count = len(events)
    with h5py.File(temporary_path, 'w') as hdf5_file:
        hdf5_file.attrs['t0_index'] = N_PRE
        hdf5_file.attrs['window_s'] = np.array(
            [-N_PRE * SAMPLE_INTERVAL_S, N_POST * SAMPLE_INTERVAL_S]
        )
        hdf5_file.attrs['description'] = (
            'Each event cropped to a common window around its own trigger time; '
            f'impact (t=0) is at sample index {N_PRE} for every event.'
        )

        waveform_group = hdf5_file.create_group('waveforms')
        waveform_datasets = {}
        for channel in REQUIRED_CHANNELS:
            dataset = waveform_group.create_dataset(
                f'C{channel}',
                shape=(count, N_SAMPLES),
                chunks=(1, 8192),
                dtype=np.float32,
                compression='gzip',
            )
            dataset.attrs['horiz_interval_s'] = SAMPLE_INTERVAL_S
            dataset.attrs['horiz_offset_s'] = -N_PRE * SAMPLE_INTERVAL_S
            dataset.attrs['t0_index'] = N_PRE
            dataset.attrs['description'] = (
                f'Channel {channel} voltage [V], shape (n_events, n_samples), '
                f'impact-centered (t=0 at index {N_PRE})'
            )
            waveform_datasets[channel] = dataset

        source_offsets = np.zeros((count, len(REQUIRED_CHANNELS)), dtype=np.float64)
        for index, event in enumerate(events):
            for channel_index, channel in enumerate(REQUIRED_CHANNELS):
                _, waveform, metadata = trc_reader.open(event['waveform_paths'][channel])
                waveform_datasets[channel][index] = center_crop(
                    waveform, metadata, event, channel
                ).astype(np.float32)
                source_offsets[index, channel_index] = metadata['HORIZ_OFFSET']
            if (index + 1) % 100 == 0 or index + 1 == count:
                print(f'  {index + 1}/{count} events', flush=True)

        target_group = hdf5_file.create_group('targets')
        target_group.create_dataset('v', data=np.array([event['v'] for event in events]))
        target_group.create_dataset('mass', data=np.array([event['mass'] for event in events]))
        target_group.create_dataset(
            'composition',
            data=np.array([event['composition'] for event in events], dtype=np.int8),
        )
        target_group['v'].attrs['units'] = 'm/s'
        target_group['mass'].attrs['units'] = 'kg'
        target_group['composition'].attrs['description'] = (
            f'0 = all runs except {COMPOSITION_RUN}; 1 = {COMPOSITION_RUN}'
        )

        metadata_group = hdf5_file.create_group('metadata')
        metadata_group.create_dataset(
            'event_num',
            data=np.array([event['event_num'] for event in events], dtype=np.int32),
        )
        metadata_group.create_dataset(
            'run',
            data=np.array([event['run'] for event in events], dtype=object),
            dtype=h5py.string_dtype(),
        )
        offsets_dataset = metadata_group.create_dataset(
            'source_horiz_offset_s', data=source_offsets
        )
        offsets_dataset.attrs['description'] = (
            'Original .trc HORIZ_OFFSET per event and channel (columns = C3..C8)'
        )

    os.replace(temporary_path, path)
    size_mb = os.path.getsize(path) / 1e6
    print(f'  Saved {count:4d} events -> {path} ({size_mb:.1f} MB)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--lab-dir', required=True, help='folder with raw_data/<run>/*.trc')
    parser.add_argument('--data-dir', default=DEFAULT_DATA_DIR,
                        help='folder with {train,val,test}.h5; the centered files are written here')
    args = parser.parse_args()

    print(
        f'Window: -{N_PRE * SAMPLE_INTERVAL_S * 1e6:.3f} us to '
        f'+{N_POST * SAMPLE_INTERVAL_S * 1e6:.3f} us ({N_SAMPLES} samples, '
        f't=0 at index {N_PRE})',
        flush=True,
    )
    for split_name in SPLITS:
        events = load_split_events(split_name, args.data_dir, os.path.join(args.lab_dir, 'raw_data'))
        print(f'\n{split_name}: {len(events)} events', flush=True)
        output_path = os.path.join(args.data_dir, f'{split_name}_centered.h5')
        write_hdf5(output_path, events)

    print('\nDone.')


if __name__ == '__main__':
    main()
