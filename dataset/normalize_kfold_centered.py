"""Step 3 of the dataset: the normalized ten-fold file used by the ConvTransformer.

Reads all impacts of <data-dir>/{train,val,test}_centered.h5 (create_dataset_centered.py) and
writes <data-dir>/normalized_kfold_centered.h5 with
  waveforms   the six channels C3-C8 of every impact after sign(x) * log1p(|x|), float16
  targets     ln(v), ln(mass), composition (run label, 0/1)
  folds/k1..k10  train / validation / test indices of each fold (fold k tests on the k-th tenth,
              validates on the next one and trains on the other eight; the tenths are stratified
              over speed, mass and composition, random seed 42) and the per-channel waveform and
              target mean and standard deviation of that fold's training impacts, used to
              z-score its inputs and targets.

Usage: python normalize_kfold_centered.py [--data-dir ../data]
"""

import argparse
import os
import time

import h5py
import numpy as np

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
OUTPUT_NAME = 'normalized_kfold_centered.h5'
INPUT_SPLITS = ['train', 'val', 'test']
CHANNELS = [3, 4, 5, 6, 7, 8]
TARGET_NAMES = ['v', 'mass', 'composition']
N_FOLDS = 10
BATCH_SIZE = 4


def transform_targets(y_raw):
    """Log-transform positive regression targets; preserve binary composition."""
    y = y_raw.astype(np.float32, copy=True)
    if np.any(y[:, :2] <= 0):
        raise ValueError('Velocity and mass targets must be positive for log transform.')
    y[:, 0] = np.log(y_raw[:, 0])
    y[:, 1] = np.log(y_raw[:, 1])
    return y


def signed_log_waveforms(values):
    """Apply sign(x) * log1p(abs(x)) in place."""
    sign = np.sign(values)
    np.abs(values, out=values)
    np.log1p(values, out=values)
    values *= sign
    return values


def load_source_metadata(data_dir):
    """Read target/metadata arrays and record each main file's global offset."""
    sources = []
    target_parts = []
    event_num_parts = []
    run_parts = []
    offset = 0
    max_samples = 0

    for split_name in INPUT_SPLITS:
        path = os.path.join(data_dir, f'{split_name}_centered.h5')
        if not os.path.isfile(path):
            raise FileNotFoundError(f'Missing main dataset: {path}')

        with h5py.File(path, 'r') as hdf5_file:
            count = len(hdf5_file['targets/v'])
            target_parts.append(np.column_stack([
                hdf5_file['targets/v'][:],
                hdf5_file['targets/mass'][:],
                hdf5_file['targets/composition'][:],
            ]).astype(np.float32))
            event_num_parts.append(hdf5_file['metadata/event_num'][:])
            run_parts.append(hdf5_file['metadata/run'].asstr()[:])
            channel_lengths = {
                channel: hdf5_file[f'waveforms/C{channel}'].shape[1]
                for channel in CHANNELS
            }
            max_samples = max(max_samples, *channel_lengths.values())
            t0_index = int(hdf5_file.attrs['t0_index'])

        sources.append({'path': path, 'start': offset, 'count': count})
        offset += count
        print(f'  {split_name}: {count} events', flush=True)

    targets = transform_targets(np.concatenate(target_parts, axis=0))
    metadata = {
        'event_num': np.concatenate(event_num_parts),
        'run': np.concatenate(run_parts),
    }
    return sources, targets, metadata, max_samples, t0_index


def make_stratified_folds(y, n_folds=N_FOLDS, n_bins=3, random_state=42):
    """Distribute quantile bins for v/mass and both composition classes."""
    rng = np.random.default_rng(random_state)
    labels = np.zeros(y.shape[0], dtype=np.int64)

    for target_index in range(2):
        edges = np.unique(np.quantile(
            y[:, target_index], np.linspace(0.0, 1.0, n_bins + 1)
        ))
        bins = (
            np.zeros(y.shape[0], dtype=np.int64)
            if len(edges) <= 2
            else np.digitize(y[:, target_index], edges[1:-1], right=False)
        )
        labels = labels * n_bins + bins

    composition = y[:, 2].astype(np.int64)
    if not np.all(np.isin(composition, [0, 1])):
        raise ValueError('Composition target must contain only 0 and 1.')
    labels = labels * 2 + composition

    folds = [[] for _ in range(n_folds)]
    for label in np.unique(labels):
        label_indices = np.flatnonzero(labels == label)
        rng.shuffle(label_indices)
        for position, index in enumerate(label_indices):
            folds[position % n_folds].append(index)

    return [np.array(fold, dtype=np.int64) for fold in folds]


def fold_normalization_stats(train_indices, targets, event_sums,
                             event_sums_squared, sample_count):
    """Fit waveform and regression-target statistics on this fold's train set."""
    count = len(train_indices) * sample_count
    x_sum = event_sums[train_indices].sum(axis=0)
    x_sum_squared = event_sums_squared[train_indices].sum(axis=0)
    x_mean = x_sum / count
    x_variance = np.maximum(x_sum_squared / count - x_mean ** 2, 0.0)
    x_std = np.sqrt(x_variance) + 1e-12

    y_mean = targets[train_indices, :2].mean(axis=0)
    y_std = targets[train_indices, :2].std(axis=0) + 1e-30
    return (
        x_mean.reshape(len(CHANNELS), 1).astype(np.float32),
        x_std.reshape(len(CHANNELS), 1).astype(np.float32),
        y_mean.astype(np.float32),
        y_std.astype(np.float32),
    )


def write_shared_dataset(sources, targets, metadata, folds, max_samples,
                         t0_index, output_path):
    """Write one copy of each transformed sample plus folds and train-only stats."""
    count = len(targets)
    fold_count = len(folds)
    if fold_count < 3:
        raise ValueError('At least three folds are required for train/val/test rotation.')
    temporary_path = f'{output_path}.tmp'
    if os.path.exists(temporary_path):
        os.remove(temporary_path)

    event_sums = np.zeros((count, len(CHANNELS)), dtype=np.float64)
    event_sums_squared = np.zeros((count, len(CHANNELS)), dtype=np.float64)

    with h5py.File(temporary_path, 'w') as hdf5_file:
        hdf5_file.attrs['waveform_transform'] = 'sign(x) * log1p(abs(x))'
        hdf5_file.attrs['waveform_storage'] = 'float16; z-score statistics are fold-specific'
        hdf5_file.attrs['target_columns'] = np.array(TARGET_NAMES, dtype=h5py.string_dtype())
        hdf5_file.attrs['target_transforms'] = 'v=ln(v), mass=ln(mass), composition=unchanged binary'
        hdf5_file.attrs['channel_order'] = np.array(CHANNELS, dtype=np.int16)
        hdf5_file.attrs['t0_index'] = t0_index

        waveform_chunks = (1, len(CHANNELS), min(max_samples, 8192))
        waveform_dataset = hdf5_file.create_dataset(
            'waveforms',
            shape=(count, len(CHANNELS), max_samples),
            dtype=np.float16,
            chunks=waveform_chunks,
            compression='gzip',
            compression_opts=1,
        )
        hdf5_file.create_dataset('targets', data=targets, dtype=np.float32)

        metadata_group = hdf5_file.create_group('metadata')
        metadata_group.create_dataset('event_num', data=metadata['event_num'])
        metadata_group.create_dataset(
            'run', data=metadata['run'], dtype=h5py.string_dtype()
        )

        for source in sources:
            print(f"Transforming {os.path.basename(source['path'])}...", flush=True)
            with h5py.File(source['path'], 'r') as source_file:
                for batch_start in range(0, source['count'], BATCH_SIZE):
                    batch_end = min(batch_start + BATCH_SIZE, source['count'])
                    global_start = source['start'] + batch_start
                    global_end = source['start'] + batch_end
                    values = np.zeros(
                        (batch_end - batch_start, len(CHANNELS), max_samples),
                        dtype=np.float32,
                    )
                    for channel_index, channel in enumerate(CHANNELS):
                        waveform = source_file[f'waveforms/C{channel}'][batch_start:batch_end]
                        values[:, channel_index, :waveform.shape[1]] = waveform

                    signed_log_waveforms(values)
                    event_sums[global_start:global_end] = values.sum(
                        axis=2, dtype=np.float64
                    )
                    for channel_index in range(len(CHANNELS)):
                        channel_values = values[:, channel_index, :]
                        event_sums_squared[global_start:global_end, channel_index] = np.einsum(
                            'ij,ij->i', channel_values, channel_values, dtype=np.float64
                        )
                    waveform_dataset[global_start:global_end] = values.astype(np.float16)

                    if batch_end == source['count'] or batch_end % 128 == 0:
                        print(
                            f"  {os.path.basename(source['path'])}: "
                            f'{batch_end}/{source["count"]} events',
                            flush=True,
                        )

        folds_group = hdf5_file.create_group('folds')
        for fold_index in range(fold_count):
            fold_number = fold_index + 1
            test_indices = np.sort(folds[fold_index])
            val_indices = np.sort(folds[(fold_index + 1) % fold_count])
            train_indices = np.sort(np.concatenate([
                folds[index] for index in range(fold_count)
                if index not in (fold_index, (fold_index + 1) % fold_count)
            ]))

            fold_group = folds_group.create_group(f'k{fold_number}')
            fold_group.create_dataset('train_indices', data=train_indices, dtype=np.int32)
            fold_group.create_dataset('val_indices', data=val_indices, dtype=np.int32)
            fold_group.create_dataset('test_indices', data=test_indices, dtype=np.int32)

            x_mean, x_std, y_mean, y_std = fold_normalization_stats(
                train_indices, targets, event_sums, event_sums_squared, max_samples
            )
            fold_group.create_dataset('x_mean', data=x_mean)
            fold_group.create_dataset('x_std', data=x_std)
            fold_group.create_dataset('y_mean', data=y_mean)
            fold_group.create_dataset('y_std', data=y_std)
            fold_group.attrs['normalization_fit'] = 'train_indices only'
            fold_group.attrs['composition_encoding'] = 'binary 0/1; not standardized'
            print(
                f'Fold k{fold_number}: train={len(train_indices)} '
                f'val={len(val_indices)} test={len(test_indices)} indexed',
                flush=True,
            )

    os.replace(temporary_path, output_path)
    print(
        f'Published {output_path} with {count} unique events '
        f'({os.path.getsize(output_path) / 1e9:.2f} GB)',
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data-dir', default=DEFAULT_DATA_DIR,
                        help='folder with {train,val,test}_centered.h5; the output is written here')
    args = parser.parse_args()
    start_time = time.time()
    print('Reading main dataset labels and metadata...', flush=True)
    sources, targets, metadata, max_samples, t0_index = load_source_metadata(args.data_dir)
    print(
        f'Events: {len(targets)}; waveform shape: '
        f'({len(CHANNELS)}, {max_samples}); building stratified folds...',
        flush=True,
    )
    folds = make_stratified_folds(targets)
    write_shared_dataset(sources, targets, metadata, folds, max_samples, t0_index,
                         os.path.join(args.data_dir, OUTPUT_NAME))
    print(f'Finished in {time.time() - start_time:.1f}s', flush=True)


if __name__ == '__main__':
    main()
