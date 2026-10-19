"""Predict the speed of every impact with the ten trained ConvTransformer models, without training.

For each fold k, the model trained on that fold (<models_dir>/*_k<k>_seed*.pt, written by
train.py) predicts the fold's training, validation and test impacts of
normalized_kfold_centered.h5, exactly as train.py does after training. The rows are written to
<out_dir>/v_kfold_predictions.csv in the same format and order (folds 1-10; training, validation,
test). With the models of the paper this reproduces the predictions used in the paper, up to
floating-point differences between machines.

The waveforms of all impacts (~30 GB as float16) are read once and kept in memory, so this needs
~32 GB of memory. It runs on a GPU if one is available (about 5 minutes), otherwise (much more
slowly) on the CPU.

Usage: python predict.py [--data_dir ../data] [--models_dir models] [--out_dir results]
"""
import argparse
import glob
import os
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import train as T

SPLITS = ('train', 'val', 'test')


class FoldSplit(Dataset):
    """One split of one fold, indexing into the waveforms of all impacts held in memory. Items and
    normalization attributes are the same as those of train.IDEXVelocityDataset."""

    def __init__(self, waveforms, targets, runs, event_nums, fold_group, split):
        self.indices = fold_group[f'{split}_indices'][:].astype(np.int64)
        self.waveforms = waveforms
        self.y_mean_v = float(fold_group['y_mean'][0])
        self.y_std_v = float(fold_group['y_std'][0])
        self.x_mean = torch.from_numpy(fold_group['x_mean'][:].astype(np.float32)).view(1, T.N_CHANNELS, 1)
        self.x_std = torch.from_numpy(fold_group['x_std'][:].astype(np.float32)).view(1, T.N_CHANNELS, 1)
        y_norm = ((targets[self.indices, 0] - self.y_mean_v) / self.y_std_v).reshape(-1, 1)
        self.Y = torch.from_numpy(y_norm.astype(np.float32))
        self.run = [runs[i] for i in self.indices]
        self.event_num = event_nums[self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return torch.from_numpy(self.waveforms[self.indices[i]]), self.Y[i], torch.ones(1)


def load_model(models_dir, fold):
    paths = glob.glob(os.path.join(models_dir, f'*_k{fold}_seed*.pt'))
    if len(paths) != 1:
        raise FileNotFoundError(f'expected one checkpoint for fold {fold} in {models_dir}, found {len(paths)}')
    ckpt = torch.load(paths[0], map_location=T.DEVICE, weights_only=False)
    model = T.ConvTransformer(n_channels=T.N_CHANNELS, stem_channels=tuple(ckpt['stem_channels']),
                              d_model=ckpt['d_model'], nhead=ckpt['nhead'], num_layers=ckpt['num_layers'],
                              dim_feedforward=ckpt['dim_feedforward'], output_size=1).to(T.DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    return model, ckpt['seed'], os.path.basename(paths[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data_dir', default=T.DEFAULT_DATA_DIR, help='folder with the k-fold HDF5 file')
    parser.add_argument('--dataset', default='normalized_kfold_centered.h5', help='k-fold HDF5 file in --data_dir')
    parser.add_argument('--models_dir', default='models',
                        help='folder with the ten checkpoints (relative to this script unless absolute)')
    parser.add_argument('--out_dir', default='results',
                        help='folder for v_kfold_predictions.csv (relative to this script unless absolute)')
    parser.add_argument('--batch_size', type=int, default=16)
    args = parser.parse_args()

    models_dir = os.path.join(T.BASE, args.models_dir)
    out_dir = os.path.join(T.BASE, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'v_kfold_predictions.csv')
    if os.path.exists(csv_path):
        os.remove(csv_path)                       # train.append_csv_rows appends
    print(f'Device: {T.DEVICE}')

    with h5py.File(os.path.join(args.data_dir, args.dataset), 'r') as hf:
        t0 = time.time()
        waveforms = hf['waveforms'][:]                                   # (n_impacts, 6, n_samples) float16
        targets = hf['targets'][:]
        runs = list(hf['metadata/run'].asstr()[:])
        event_nums = hf['metadata/event_num'][:].astype(np.int64)
        print(f'Loaded the waveforms of {len(targets)} impacts in {time.time() - t0:.0f} s '
              f'({waveforms.nbytes / 1e9:.1f} GB)', flush=True)

        for fold in range(1, 11):
            model, seed, name = load_model(models_dir, fold)
            print(f'Fold {fold}: {name}', flush=True)
            for split in SPLITS:
                ds = FoldSplit(waveforms, targets, runs, event_nums, hf[f'folds/k{fold}'], split)
                loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0,
                                    pin_memory=T.DEVICE.type == 'cuda')
                pred_norm, true_norm = T.predict(model, loader)
                T.append_csv_rows(csv_path, fold, seed, split, ds, pred_norm, true_norm)
    print(f'Predictions of all folds -> {csv_path}')


if __name__ == '__main__':
    main()
