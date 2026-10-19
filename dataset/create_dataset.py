"""Step 1 of the dataset: select the impacts and split them into train / validation / test.

For every run folder in <lab-dir>/raw_data that has a reference-speed file
<lab-dir>/truth_data/<run>_filtered.csv (columns event_num, mass_kg, velocity_m_s), the impacts with
all six scope channels (C3-C8, one LeCroy .trc file per channel and impact, named
C<channel>--<stamp>--<event>.trc) are collected and split 80/10/10, stratified over speed
quantiles (random seed 42). Each split is written as <out-dir>/{train,val,test}.h5 with the
full scope records; records shorter than the longest one are zero-padded at the end.

These files define the impacts and their split; create_dataset_centered.py then crops every
record to a common window around its own trigger, which is what all analyses use.

Usage: python create_dataset.py --lab-dir /path/to/lab_data [--out-dir ../data]
"""

import argparse
import csv
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from readTrcDoner import Trc  # noqa: E402  LeCroy .trc reader

DEFAULT_OUT_DIR = os.path.join(os.path.dirname(HERE), 'data')
REQUIRED_CHANNELS = [3, 4, 5, 6, 7, 8]
COMPOSITION_RUN = '2025_02_04_run0'
RANDOM_SEED = 42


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


def load_events(raw_data_dir, truth_data_dir):
    print('Collecting events and target metadata...')
    events = []

    for run in sorted(os.listdir(raw_data_dir)):
        run_dir = os.path.join(raw_data_dir, run)
        if not os.path.isdir(run_dir):
            continue

        truth_csv = os.path.join(truth_data_dir, f'{run}_filtered.csv')
        if not os.path.isfile(truth_csv):
            print(f'  [{run}] filtered truth CSV missing - skipping')
            continue

        stamp = get_date_stamp(run_dir)
        if stamp is None:
            print(f'  [{run}] expected exactly one TRC filename stamp - skipping')
            continue

        present_files = set(os.listdir(run_dir))
        with open(truth_csv, newline='') as csv_file:
            rows = list(csv.DictReader(csv_file))

        loaded = 0
        skipped = 0
        for row in rows:
            event_num = int(row['event_num'])
            missing_channels = [
                channel for channel in REQUIRED_CHANNELS
                if trc_filename(channel, stamp, event_num) not in present_files
            ]
            if missing_channels:
                print(
                    f'  [{run}] event {event_num:05d} missing channels '
                    f'{missing_channels} - skipping'
                )
                skipped += 1
                continue

            events.append({
                'run': run,
                'event_num': event_num,
                'v': float(row['velocity_m_s']),
                'mass': float(row['mass_kg']),
                'composition': int(run == COMPOSITION_RUN),
                'waveform_paths': {
                    channel: os.path.join(run_dir, trc_filename(channel, stamp, event_num))
                    for channel in REQUIRED_CHANNELS
                },
            })
            loaded += 1

        print(f'  [{run}] {loaded} loaded, {skipped} skipped')

    return events


def split_indices(velocities, random_seed=RANDOM_SEED):
    """Create an 80/10/10 split stratified over velocity quantile bins."""
    count = len(velocities)
    bin_count = min(10, count // 3)
    indices = np.arange(count)

    if bin_count >= 2:
        from sklearn.model_selection import train_test_split

        quantiles = np.percentile(velocities, np.linspace(0, 100, bin_count + 1))
        strat_labels = np.digitize(velocities, np.unique(quantiles[1:-1]))
        try:
            train_val, test = train_test_split(
                indices,
                test_size=0.10,
                random_state=random_seed,
                stratify=strat_labels,
            )
            train, val = train_test_split(
                train_val,
                test_size=0.10 / 0.90,
                random_state=random_seed,
                stratify=strat_labels[train_val],
            )
            return train, val, test
        except ValueError as error:
            print(f'  Stratified split failed ({error}); using velocity-sorted split')

    order = np.argsort(velocities)
    test = order[9::10]
    val = order[8::10]
    held_out = np.concatenate((test, val))
    train = np.setdiff1d(order, held_out, assume_unique=True)
    return train, val, test


def write_hdf5(path, indices, events):
    selected = [events[index] for index in indices]
    temporary_path = f'{path}.tmp'
    trc_reader = Trc()
    with h5py.File(temporary_path, 'w') as hdf5_file:
        waveform_group = hdf5_file.create_group('waveforms')
        waveform_datasets = {}
        for channel in REQUIRED_CHANNELS:
            waveform_datasets[channel] = waveform_group.create_dataset(
                f'C{channel}',
                shape=(len(selected), 0),
                maxshape=(None, None),
                chunks=(1, 8192),
                dtype=np.float32,
                fillvalue=0.0,
                compression='gzip',
            )

        kept_events = []
        for event in selected:
            waveforms = {}
            channel_metadata = {}
            try:
                for channel in REQUIRED_CHANNELS:
                    _, waveform, metadata = trc_reader.open(event['waveform_paths'][channel])
                    waveforms[channel] = waveform.astype(np.float32)
                    channel_metadata[channel] = metadata
            except Exception as error:
                print(
                    f"  [{event['run']}] event {event['event_num']:05d} "
                    f"Ch{channel} read error: {error} - skipping"
                )
                continue

            output_index = len(kept_events)
            for channel, waveform in waveforms.items():
                dataset = waveform_datasets[channel]
                if len(waveform) > dataset.shape[1]:
                    dataset.resize(len(waveform), axis=1)
                dataset[output_index, :len(waveform)] = waveform
                if output_index == 0:
                    dataset.attrs['horiz_interval_s'] = channel_metadata[channel]['HORIZ_INTERVAL']
                    dataset.attrs['horiz_offset_s'] = channel_metadata[channel]['HORIZ_OFFSET']
                    dataset.attrs['description'] = (
                        f'Channel {channel} voltage [V], shape (n_events, n_samples)'
                    )
            kept_events.append(event)

        for dataset in waveform_datasets.values():
            dataset.resize(len(kept_events), axis=0)

        target_group = hdf5_file.create_group('targets')
        target_group.create_dataset('v', data=np.array([event['v'] for event in kept_events]))
        target_group.create_dataset('mass', data=np.array([event['mass'] for event in kept_events]))
        target_group.create_dataset(
            'composition',
            data=np.array([event['composition'] for event in kept_events], dtype=np.int8),
        )
        target_group['v'].attrs['units'] = 'm/s'
        target_group['mass'].attrs['units'] = 'kg'
        target_group['composition'].attrs['description'] = (
            f'0 = all runs except {COMPOSITION_RUN}; 1 = {COMPOSITION_RUN}'
        )

        metadata_group = hdf5_file.create_group('metadata')
        metadata_group.create_dataset(
            'event_num',
            data=np.array([event['event_num'] for event in kept_events], dtype=np.int32),
        )
        metadata_group.create_dataset(
            'run',
            data=np.array([event['run'] for event in kept_events], dtype=object),
            dtype=h5py.string_dtype(),
        )

    os.replace(temporary_path, path)
    size_mb = os.path.getsize(path) / 1e6
    print(f'  Saved {len(kept_events):4d} events -> {path} ({size_mb:.1f} MB)')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--lab-dir', required=True,
                        help='folder with raw_data/<run>/*.trc and truth_data/<run>_filtered.csv')
    parser.add_argument('--out-dir', default=DEFAULT_OUT_DIR, help='where {train,val,test}.h5 are written')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    events = load_events(os.path.join(args.lab_dir, 'raw_data'), os.path.join(args.lab_dir, 'truth_data'))
    count = len(events)
    print(f'\nTotal events with matching truth and channels: {count}')
    if count == 0:
        print('No valid events found. Exiting.')
        sys.exit(1)

    velocities = np.array([event['v'] for event in events])
    train_indices, val_indices, test_indices = split_indices(velocities)
    print(
        f'Split sizes: train={len(train_indices)}, '
        f'val={len(val_indices)}, test={len(test_indices)}'
    )

    print('\nWriting HDF5 files...')
    for split_name, indices in [
        ('train', train_indices),
        ('val', val_indices),
        ('test', test_indices),
    ]:
        output_path = os.path.join(args.out_dir, f'{split_name}.h5')
        write_hdf5(output_path, indices, events)

    print('\nDone.')


if __name__ == '__main__':
    main()
