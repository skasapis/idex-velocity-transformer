"""Train and test the ConvTransformer speed model on one fold of the ten-fold cross-validation.

Input: the six IDEX channels C3-C8 of every impact from normalized_kfold_centered.h5
(dataset/normalize_kfold_centered.py), z-scored per channel with the statistics of the fold's
training impacts. Target: ln(speed), z-scored the same way. Model: a convolutional stem
(five strided 1-D convolutions) that turns each record into a sequence of tokens, a transformer
encoder, mean pooling and a small regression head.

Speeds below ~10 km/s are rare in the dataset (~5% of the impacts), so the training batches are
drawn with a WeightedRandomSampler whose weights are inversely proportional to the smoothed
density of the training targets (--weighting_mode sampler, used in the paper; see
compute_inverse_density_weights()). The loss is the plain mean squared error; validation and
test use the plain mean squared error in every mode. Other modes: "loss" (per-sample loss
weights instead of oversampling), "both", "none" (unweighted).

Training stops when the validation loss has not improved for 50 epochs; the checkpoint with the
lowest validation loss is saved to <models_dir> and used to predict the fold's training,
validation and test impacts, which are appended to <out_dir>/v_kfold_predictions.csv.
The defaults are the settings of the paper; train_all_folds.sh runs all ten folds.

Usage: python train.py --fold 1 [--data_dir ../data] [--out_dir results_retrained]
                       [--models_dir models_retrained] [--wandb]
Requires a CUDA or Apple MPS GPU and enough memory to hold the fold's waveforms (~32 GB).
"""

import os
import csv
import math
import time
import random
import argparse
import numpy as np
import h5py
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d
from torch.utils.data import Dataset, DataLoader

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(BASE), 'data')

CHANNELS = [3, 4, 5, 6, 7, 8]  # C3-C8
N_CHANNELS = len(CHANNELS)

STEM_STRIDES = [5, 5, 5, 5, 2]
STEM_KERNELS = [11, 11, 11, 11, 5]

# Inverse-density weighting knobs -- see compute_inverse_density_weights().
WEIGHT_N_BINS = 25
WEIGHT_SMOOTH_SIGMA = 1.5
# "loss" mode: bounded tightly -- a per-sample LOSS multiplier this large can
# destabilize/dominate a single batch's gradient.
WEIGHT_CLIP_MIN = 0.2
WEIGHT_CLIP_MAX = 5.0
# "sampler" mode: bounded much wider -- this only reshapes SELECTION
# probability (with replacement, over a whole epoch), so there's no
# per-batch-gradient-domination risk the way there is for a loss multiplier;
# a wide range lets the sampler actually reach parity for the rarest bins
# (<2km/s is ~0.6% of training data -- a 5x cap couldn't fix that).
SAMPLER_CLIP_MIN = 0.05
SAMPLER_CLIP_MAX = 30.0


def conv_stem_output_length(seq_len):
    L = seq_len
    for k, s in zip(STEM_KERNELS, STEM_STRIDES):
        pad = k // 2
        L = (L + 2 * pad - k) // s + 1
    return L


def compute_inverse_density_weights(y_norm, n_bins=WEIGHT_N_BINS, smooth_sigma=WEIGHT_SMOOTH_SIGMA,
                                      clip_min=WEIGHT_CLIP_MIN, clip_max=WEIGHT_CLIP_MAX):
    """Per-sample training weight, continuous and inversely proportional to
    the local density of y_norm (normalized log-velocity) in this training
    set -- NOT a hard threshold. Steps:
      1. Histogram y_norm into n_bins.
      2. Smooth bin counts with a Gaussian (avoids noisy weights from bins
         with only a handful of samples).
      3. density = smoothed_counts / total -- each sample's weight is
         1/density at its own bin, so rarer regions get proportionally more.
      4. Clip to [clip_min, clip_max] (applied to the mean-1.0-normalized
         weight, so the bounds are interpretable as "x times average") so a
         single extremely-rare sample can't dominate/destabilize training.
      5. Re-normalize to mean 1.0 A SECOND TIME, after clipping -- clipping
         a skewed distribution asymmetrically (capping only the long high
         -weight tail, since low-weight values rarely hit clip_min) pulls
         the mean below 1.0 again; without this second pass the realized
         average weight silently drifts (observed: 0.67 instead of 1.0 in
         an early test run here), which shifts the effective loss scale
         instead of preserving it. This means the actual post-clip min/max
         can end up a bit outside [clip_min, clip_max] (scaled by however
         far step 4's mean was from 1.0) -- the bounds are approximate, but
         mean=1.0 is exact, which matters more for keeping this comparable
         to the unweighted run's loss scale.
    """
    y = y_norm.ravel()
    counts, edges = np.histogram(y, bins=n_bins)
    counts_smooth = gaussian_filter1d(counts.astype(np.float64), sigma=smooth_sigma)
    counts_smooth = np.maximum(counts_smooth, 1e-6)
    density = counts_smooth / counts_smooth.sum()

    bin_idx = np.clip(np.digitize(y, edges[1:-1]), 0, n_bins - 1)
    raw_weight = 1.0 / density[bin_idx]
    weight = raw_weight / raw_weight.mean()
    weight = np.clip(weight, clip_min, clip_max)
    weight = weight / weight.mean()  # re-normalize after clipping, see docstring point 5
    return weight.astype(np.float32)


# training requires a GPU (checked in __main__); predict.py imports this module and also runs on a CPU
DEVICE = torch.device('cuda' if torch.cuda.is_available()
                      else 'mps' if torch.backends.mps.is_available() else 'cpu')
torch.backends.cudnn.benchmark = True


class IDEXVelocityDataset(Dataset):
    """Same as the unweighted script's dataset, plus optional per-sample
    training weight/sampler-weight arrays (see compute_inverse_density_
    weights()). __getitem__ always returns a 3-tuple (X, y, weight) --
    weight is all-1.0 unless weighting_mode is "loss"/"both" (val/test
    always get weighting_mode="none"), so run_epoch()/predict() have one
    uniform code path. self.sampler_weights (numpy, or None) is exposed
    separately since WeightedRandomSampler needs it directly, not per-item."""

    def __init__(self, h5_path, fold_num, split, weighting_mode='none'):
        print(f"  Loading {h5_path} fold=k{fold_num} split={split}...")
        t0 = time.time()
        with h5py.File(h5_path, 'r') as hf:
            fold_group = hf[f'folds/k{fold_num}']
            indices = fold_group[f'{split}_indices'][:].astype(np.int64)
            X_norm = hf['waveforms'][indices, :, :]  # signed-log float16, shared across folds
            targets = hf['targets'][indices, :]
            self.y_mean_v = float(fold_group['y_mean'][0])
            self.y_std_v = float(fold_group['y_std'][0])
            x_mean = fold_group['x_mean'][:].astype(np.float32)
            x_std = fold_group['x_std'][:].astype(np.float32)
            self.event_num = hf['metadata/event_num'][indices].astype(np.int64)
            self.run = [
                value.decode() if isinstance(value, bytes) else value
                for value in hf['metadata/run'].asstr()[indices]
            ]

        self._n = X_norm.shape[0]
        self._seq_len = X_norm.shape[2]
        self.X = torch.from_numpy(X_norm)
        Y_norm_v = ((targets[:, 0] - self.y_mean_v) / self.y_std_v).reshape(-1, 1)
        self.Y = torch.from_numpy(Y_norm_v.astype(np.float32))
        self.x_mean = torch.from_numpy(x_mean).view(1, N_CHANNELS, 1)
        self.x_std = torch.from_numpy(x_std).view(1, N_CHANNELS, 1)

        if weighting_mode in ('loss', 'both'):
            w = compute_inverse_density_weights(Y_norm_v, clip_min=WEIGHT_CLIP_MIN, clip_max=WEIGHT_CLIP_MAX)
            print(f"    Inverse-density LOSS weights: min={w.min():.3f} max={w.max():.3f} "
                  f"mean={w.mean():.3f} (should be ~1.0)")
        else:
            w = np.ones(self._n, dtype=np.float32)
        self.W = torch.tensor(w).unsqueeze(-1)  # (N, 1), matches Y's shape

        if weighting_mode in ('sampler', 'both'):
            self.sampler_weights = compute_inverse_density_weights(
                Y_norm_v, clip_min=SAMPLER_CLIP_MIN, clip_max=SAMPLER_CLIP_MAX)
            sw = self.sampler_weights
            print(f"    Inverse-density SAMPLER weights: min={sw.min():.3f} max={sw.max():.3f} "
                  f"mean={sw.mean():.3f} (should be ~1.0)")
        else:
            self.sampler_weights = None

        print(f"    Loaded in {time.time() - t0:.2f}s ({X_norm.nbytes / 1e6:.1f} MB)")

    def __len__(self):
        return self._n

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.W[idx]

    @property
    def seq_len(self):
        return self._seq_len


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class ConvStem(nn.Module):
    def __init__(self, n_channels, stem_channels, d_model):
        super().__init__()
        chans = [n_channels] + list(stem_channels) + [d_model]
        layers = []
        for i in range(5):
            pad = STEM_KERNELS[i] // 2
            layers.append(nn.Conv1d(chans[i], chans[i + 1], kernel_size=STEM_KERNELS[i],
                                     stride=STEM_STRIDES[i], padding=pad))
            layers.append(nn.BatchNorm1d(chans[i + 1]))
            layers.append(nn.GELU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ConvTransformer(nn.Module):
    def __init__(self, n_channels=6, stem_channels=(32, 64, 128, 128), d_model=128, nhead=8,
                 num_layers=4, dim_feedforward=256, dropout=0.1, output_size=1):
        super().__init__()
        if d_model % nhead != 0:
            snapped = max(nhead, round(d_model / nhead) * nhead)
            print(f"WARNING: d_model={d_model} not divisible by nhead={nhead}; snapping d_model to {snapped}")
            d_model = snapped
        self.d_model = d_model
        self.stem = ConvStem(n_channels, stem_channels, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_size),
        )

    def forward(self, x):
        tokens = self.stem(x)
        tokens = tokens.transpose(1, 2)
        tokens = self.pos_enc(tokens)
        tokens = self.encoder(tokens)
        pooled = tokens.mean(dim=1)
        return self.head(pooled)


def run_epoch(model, loader, criterion, optimizer=None, use_weights=False):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss = 0.0
    ctx = torch.enable_grad() if training else torch.no_grad()
    x_mean = loader.dataset.x_mean.to(DEVICE)
    x_std = loader.dataset.x_std.to(DEVICE)
    with ctx:
        for X, y, w in loader:
            X = X.to(DEVICE, dtype=torch.float32, non_blocking=True)
            X.sub_(x_mean).div_(x_std)
            y = y.to(DEVICE)
            pred = model(X)
            assert pred.shape == y.shape, (
                f"shape mismatch: pred={tuple(pred.shape)} vs y={tuple(y.shape)} -- "
                f"nn.MSELoss would silently broadcast this into a wrong loss"
            )
            if training and use_weights:
                w = w.to(DEVICE)
                assert w.shape == y.shape
                loss = (w * (pred - y) ** 2).mean()
            else:
                loss = criterion(pred, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(X)
    return total_loss / len(loader.dataset)


def predict(model, loader):
    """Returns (pred_norm, true_norm) as flat (N,) numpy arrays."""
    model.eval()
    preds, trues = [], []
    x_mean = loader.dataset.x_mean.to(DEVICE)
    x_std = loader.dataset.x_std.to(DEVICE)
    with torch.no_grad():
        for X, y, w in loader:
            X = X.to(DEVICE, dtype=torch.float32, non_blocking=True)
            X.sub_(x_mean).div_(x_std)
            pred = model(X)
            assert pred.shape == y.shape
            preds.append(pred.cpu().numpy())
            trues.append(y.numpy())
    return np.concatenate(preds).ravel(), np.concatenate(trues).ravel()


def append_csv_rows(csv_path, fold, seed, split, ds, pred_norm, true_norm):
    true_log = true_norm * ds.y_std_v + ds.y_mean_v
    pred_log = pred_norm * ds.y_std_v + ds.y_mean_v
    true_kms = np.exp(true_log) * 1e-3
    pred_kms = np.exp(pred_log) * 1e-3
    error_kms = pred_kms - true_kms

    is_new = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='') as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(['fold', 'seed', 'split', 'run', 'event_num', 'sample_idx',
                        'true_velocity_km_s', 'pred_velocity_km_s', 'error_km_s'])
        for i in range(len(true_kms)):
            w.writerow([fold, seed, split, ds.run[i], int(ds.event_num[i]), i,
                        f'{true_kms[i]:.6f}', f'{pred_kms[i]:.6f}', f'{error_kms[i]:.6f}'])
    print(f"Appended {len(true_kms)} {split} rows to {csv_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train and test the ConvTransformer speed model on '
                                                   'one fold of the ten-fold cross-validation.')
    parser.add_argument('--fold', type=int, required=True, choices=range(1, 11))
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--stem_channels', type=int, nargs='+', default=[32, 64, 128, 128])
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--nhead', type=int, default=8)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--dim_feedforward', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=1, help='random seed (the paper used 1)')
    parser.add_argument('--data_dir', type=str, default=DEFAULT_DATA_DIR,
                         help='folder with the k-fold HDF5 file')
    parser.add_argument('--out_dir', type=str, default='results_retrained',
                         help='folder for v_kfold_predictions.csv (relative to this script unless absolute)')
    parser.add_argument('--models_dir', type=str, default='models_retrained',
                         help='folder for the best checkpoint (relative to this script unless absolute)')
    parser.add_argument('--wandb', action='store_true', help='log the run to Weights & Biases (offline)')
    parser.add_argument('--weighting_mode', type=str, default='sampler',
                         choices=['sampler', 'loss', 'both', 'none'],
                         help='How to correct TRAINING for velocity-range imbalance -- see module '
                              'docstring. "sampler" (default): WeightedRandomSampler oversamples '
                              'rare velocity ranges, loss stays plain MSE. "loss": original '
                              'approach, per-sample loss upweighting only. "both": both at once '
                              '(not recommended by default). "none": unweighted, matches the '
                              'original unweighted sweep.')
    parser.add_argument('--dataset', type=str, default='normalized_kfold_centered.h5',
                         help='k-fold HDF5 file in --data_dir')
    args = parser.parse_args()
    if DEVICE.type == 'cpu':
        raise RuntimeError('No CUDA or MPS GPU found. Training requires a GPU.')

    seed = args.seed if args.seed is not None else random.randint(0, 2**31 - 1)
    torch.manual_seed(seed)
    print(f"Random seed: {seed}")

    RESULTS_DIR = os.path.join(BASE, args.out_dir)      # unchanged if args.out_dir is absolute
    CSV_PATH = os.path.join(RESULTS_DIR, 'v_kfold_predictions.csv')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    MODELS_DIR = os.path.join(BASE, args.models_dir)
    os.makedirs(MODELS_DIR, exist_ok=True)

    stem_channels = tuple(args.stem_channels)
    fold = args.fold

    shared_dataset = os.path.join(args.data_dir, args.dataset)
    train_ds = IDEXVelocityDataset(
        shared_dataset, fold, 'train', weighting_mode=args.weighting_mode
    )
    val_ds = IDEXVelocityDataset(shared_dataset, fold, 'val')
    test_ds = IDEXVelocityDataset(shared_dataset, fold, 'test')

    assert abs(train_ds.y_mean_v - val_ds.y_mean_v) < 1e-9
    assert abs(train_ds.y_mean_v - test_ds.y_mean_v) < 1e-9

    n_tokens = conv_stem_output_length(train_ds.seq_len)
    print(f"Fold: k{fold}  (velocity-only, weighting_mode={args.weighting_mode})")
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")
    print(f"Input shape: ({N_CHANNELS}, {train_ds.seq_len})  ->  {n_tokens} tokens "
          f"(conv stem, channels={stem_channels})")
    print(f"Device: {DEVICE}\n")

    shuffle_gen = torch.Generator()
    shuffle_gen.manual_seed(seed)
    use_loss_weights = args.weighting_mode in ('loss', 'both')
    if args.weighting_mode in ('sampler', 'both'):
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=torch.as_tensor(train_ds.sampler_weights, dtype=torch.double),
            num_samples=len(train_ds), replacement=True, generator=shuffle_gen)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                   drop_last=False, pin_memory=True, num_workers=0)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                   drop_last=False, pin_memory=True, num_workers=0, generator=shuffle_gen)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             pin_memory=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              pin_memory=True, num_workers=0)
    train_eval_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                                    pin_memory=True, num_workers=0)

    model = ConvTransformer(
        n_channels=N_CHANNELS, stem_channels=stem_channels, d_model=args.d_model,
        nhead=args.nhead, num_layers=args.num_layers, dim_feedforward=args.dim_feedforward,
        dropout=args.dropout, output_size=1,
    ).to(DEVICE)
    d_model_used = model.d_model
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=15, verbose=True
    )

    run_name = "convtransformer_v_{}_lr{}_ep{}_stem{}_dm{}_nh{}_nl{}_ff{}_dr{}_bs{}_wd{}_k{}_seed{}".format(
        args.weighting_mode, args.lr, args.epochs, '-'.join(str(c) for c in stem_channels), d_model_used,
        args.nhead, args.num_layers, args.dim_feedforward, args.dropout, args.batch_size, args.weight_decay,
        fold, seed,
    )
    print(f"Run name: {run_name}")

    if args.wandb:
        import wandb
        os.environ.setdefault('WANDB_MODE', 'offline')
        wandb.init(
            project='IDEX_velocity',
            name=run_name,
            config={
                'model': 'ConvTransformer-velocity-only-weighted', 'fold': fold, 'seed': seed,
                'stem_channels': stem_channels, 'd_model': d_model_used, 'nhead': args.nhead,
                'num_layers': args.num_layers, 'dim_feedforward': args.dim_feedforward,
                'dropout': args.dropout, 'lr': args.lr, 'weight_decay': args.weight_decay,
                'epochs': args.epochs, 'batch_size': args.batch_size,
                'weighting_mode': args.weighting_mode, 'dataset': args.dataset,
                'weight_n_bins': WEIGHT_N_BINS, 'weight_smooth_sigma': WEIGHT_SMOOTH_SIGMA,
                'weight_clip_min': WEIGHT_CLIP_MIN, 'weight_clip_max': WEIGHT_CLIP_MAX,
                'sampler_clip_min': SAMPLER_CLIP_MIN, 'sampler_clip_max': SAMPLER_CLIP_MAX,
                'n_train': len(train_ds), 'n_val': len(val_ds), 'n_test': len(test_ds),
                'seq_len': train_ds.seq_len, 'n_tokens': n_tokens, 'n_channels': N_CHANNELS,
            }
        )
        wandb.watch(model, log='all', log_freq=100)

    def log(values, **kwargs):
        if args.wandb:
            wandb.log(values, **kwargs)

    best_val = float('inf')
    epochs_since_improve = 0
    best_path = os.path.join(MODELS_DIR, f'{run_name}.pt')
    print(f"Checkpoint path: {best_path}")

    print(f"{'Epoch':>6}  {'Train Loss':>12}  {'Val Loss':>12}  {'LR':>10}")
    print('-' * 48)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, use_weights=use_loss_weights)
        val_loss = run_epoch(model, val_loader, criterion)
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            epochs_since_improve = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'stem_channels': stem_channels, 'd_model': d_model_used, 'nhead': args.nhead,
                'num_layers': args.num_layers, 'dim_feedforward': args.dim_feedforward,
                'fold': fold, 'seed': seed,
                'y_mean_v': train_ds.y_mean_v, 'y_std_v': train_ds.y_std_v,
            }, best_path)
            print(f"Saved best model: {os.path.basename(best_path)} (epoch {epoch}, val_loss={val_loss:.6f})")
        else:
            epochs_since_improve += 1

        lr = optimizer.param_groups[0]['lr']
        log({'train_loss': train_loss, 'val_loss': val_loss, 'lr': lr}, step=epoch)

        if epoch % 20 == 0 or epoch == 1:
            print(f"{epoch:>6}  {train_loss:>12.6f}  {val_loss:>12.6f}  {lr:>10.2e}")

        if epochs_since_improve >= 50:
            print(f"Early stopping at epoch {epoch}: no val_loss improvement in 50 epochs "
                  f"(best={best_val:.6f})")
            break

    ckpt = torch.load(best_path, map_location=DEVICE, weights_only=False)
    print(f"\nLoading best checkpoint for eval: {best_path}")
    model.load_state_dict(ckpt['model_state_dict'])

    for split_name, loader, ds in [('train', train_eval_loader, train_ds),
                                    ('val', val_loader, val_ds), ('test', test_loader, test_ds)]:
        pred_norm, true_norm = predict(model, loader)
        rmse_norm = float(np.sqrt(np.mean((pred_norm - true_norm) ** 2)))
        print(f"\n{split_name.capitalize()} MSE (normalised): {rmse_norm**2:.6f}")
        append_csv_rows(CSV_PATH, fold, seed, split_name, ds, pred_norm, true_norm)
        log({f'{split_name}_mse_normalised': rmse_norm**2})

    if args.wandb:
        print(f"Saving W&B run artifacts for: {run_name}")
        wandb.run.save()
        wandb.finish()
