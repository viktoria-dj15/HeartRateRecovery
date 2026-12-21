"""analyze a trained recovery model without retraining."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from ode import config
from ode.ode import ODEModel
from ode.recovery_data import read_dataset, RecoveryDataset, collate_recovery


PARAMETERS = ('A', 'B', 'alpha', 'beta', 'hr_min', 'hr_max', 'd0', 'recovery_demand')


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyze(model, loader, samples, device):
    records, curves = [], []
    by_time = defaultdict(list)
    model.eval()

    with torch.no_grad():
        for batch in loader:
            # use exactly the inputs used during training
            batch = {k: v.to(device) if torch.is_tensor(v) else v
                     for k, v in batch.items()}
            output = model(batch['subject_info'], batch['history'],
                           batch['history_lengths'], batch['hr0'],
                           batch['recovery_times'])
            times = batch['recovery_times'].cpu().numpy()
            target = batch['target_hr'].cpu().numpy()
            pred = output['predicted_hr'].cpu().numpy()
            mask = batch['recovery_mask'].bool().cpu().numpy()

            for i in range(len(pred)):
                idx = len(records)
                sample = samples[idx]
                valid = mask[i].copy()
                valid[0] = False
                error = pred[i, valid] - target[i, valid]
                if not len(error) or not np.isfinite(error).all():
                    raise ValueError(f'invalid recovery errors in sample {idx}')
                row = {
                    'sample': idx,
                    'subject_id': str(sample['subject_id']),
                    'workout_id': str(sample['workout_id']),
                    'n_points': len(error),
                    'mae': float(np.abs(error).mean()),
                    'rmse': float(np.sqrt(np.mean(error ** 2))),
                    'bias': float(error.mean()),
                    'hr0': float(batch['hr0'][i].item()),
                }
                row['target_hr0'] = float(target[i, 0])
                row['predicted_hr0'] = float(pred[i, 0])
                row['initialization_error'] = row['predicted_hr0'] - row['target_hr0']
                row['initialization_consistency_error'] = row['predicted_hr0'] - row['hr0']
                raw = sample.get('hr0_raw')
                row['hr0_raw'] = float(raw) if raw is not None and np.isfinite(raw) else None
                row['onset_review'] = bool(sample['onset_review']) if 'onset_review' in sample else None
                row['onset_review_reasons'] = str(sample.get('onset_review_reasons', ''))
                row['context_observed_fraction'] = float(np.mean(sample['context_observed_mask'])) if 'context_observed_mask' in sample else None
                row['context_corrected_fraction'] = float(np.mean(sample['context_corrected_mask'])) if 'context_corrected_mask' in sample else None
                row['n_observed_points'] = None
                row['observed_mae'] = None
                row['observed_rmse'] = None
                row['observed_bias'] = None
                row['absolute_observed_bias'] = None
                row['observed_dynamics_loss'] = None
                row['observed_dynamics_pairs'] = 0
                if 'recovery_observed_mask' in batch:
                    observed = batch['recovery_observed_mask'][i].cpu().numpy().astype(bool) & valid
                    observed_error = pred[i, observed] - target[i, observed]
                    row['n_observed_points'] = int(observed.sum())
                    if len(observed_error):
                        row['observed_mae'] = float(np.abs(observed_error).mean())
                        row['observed_rmse'] = float(np.sqrt(np.mean(observed_error**2)))
                        row['observed_bias'] = float(observed_error.mean())
                        row['absolute_observed_bias'] = abs(row['observed_bias'])
                    # same consecutive-observation dynamics diagnostic as v5.2c
                    endpoints = np.flatnonzero(batch['recovery_observed_mask'][i].cpu().numpy().astype(bool) & mask[i])
                    if len(endpoints) > 1:
                        residual = pred[i, endpoints] - target[i, endpoints]
                        changes = np.diff(residual) * (10.0 / np.diff(times[endpoints]))
                        row['observed_dynamics_loss'] = float(np.mean(changes**2))
                        row['observed_dynamics_pairs'] = len(endpoints) - 1
                for name in output['parameters']:
                    row[name] = float(output['parameters'][name][i].item())
                if 'B' in row:
                    row['tau_d_s'] = float(60 * np.exp(-row['B']))
                row['hr_max_minus_hr0'] = row['hr_max'] - row['hr0']

                # use the same hrr definition as evaluation.py
                for seconds in (60, 120):
                    hits = np.flatnonzero(np.isclose(times, seconds, rtol=1e-5, atol=1e-8))
                    key = f'hrr{seconds}'
                    row[f'{key}_true'] = None
                    row[f'{key}_pred'] = None
                    row[f'{key}_error'] = None
                    row[f'{key}_shared_baseline_error'] = None
                    if len(hits) and mask[i, 0] and mask[i, hits[0]]:
                        j = hits[0]
                        actual = float(target[i, 0] - target[i, j])
                        estimate = float(pred[i, 0] - pred[i, j])
                        row[f'{key}_true'] = actual
                        row[f'{key}_pred'] = estimate
                        row[f'{key}_error'] = estimate - actual
                        # both curves use target[0]; this is minus the signed endpoint hr error
                        row[f'{key}_shared_baseline_error'] = float(target[i,j]-pred[i,j])

                for t, e in zip(times[valid], error):
                    by_time[round(float(t), 6)].append(float(e))
                records.append(row)
                curves.append((times.copy(),
                               np.where(mask[i], target[i], np.nan),
                               np.where(mask[i], pred[i], np.nan)))
            print(f'analyzed {len(records)}/{len(samples)} recordings', flush=True)

    if not records or len(records) != len(samples):
        raise ValueError('empty dataset or inconsistent recording count')
    return records, curves, by_time


def make_plots(records, curves, by_time, out):
    # 1. mae distribution per recording and per subject
    groups = defaultdict(list)
    for r in records:
        groups[r['subject_id']].append(r)
    subjects = [{'subject_id': subject, 'n_recordings': len(rows),
                 'mean_mae': float(np.mean([r['mae'] for r in rows])),
                 'mean_bias': float(np.mean([r['bias'] for r in rows]))}
                for subject, rows in sorted(groups.items())]
    write_csv(out / 'subject_metrics.csv', subjects)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist([r['mae'] for r in records], bins=20, edgecolor='black')
    axes[1].hist([r['mean_mae'] for r in subjects], bins=20, edgecolor='black')
    for ax, title in zip(axes, ('MAE per recording', 'Mean MAE per subject')):
        ax.set(title=title, xlabel='MAE [bpm]', ylabel='count')
    save_plot(fig, out / 'mae_distribution.png')

    # 2. five best and five worst recordings by mae
    ranked = sorted(records, key=lambda r: r['mae'])
    k = min(5, len(ranked))
    fig, axes = plt.subplots(k, 2, figsize=(12, 3 * k), squeeze=False)
    for col, rows in enumerate((ranked[:k], ranked[::-1][:k])):
        for i, r in enumerate(rows):
            ax = axes[i, col]
            t, y, p = curves[r['sample']]
            ax.plot(t, y, label='target HR')
            ax.plot(t, p, '--', label='predicted HR')
            ax.scatter(t[0], y[0], facecolors='none', edgecolors='black', zorder=4, label='target at onset')
            ax.scatter(t[0], p[0], marker='x', zorder=5, label='predicted onset')
            group = 'best' if col == 0 else 'worst'
            ax.set(title=f"{group} {i+1} | sample {r['sample']} | {r['workout_id']} | MAE {r['mae']:.2f}",
                   xlabel='recovery time [s]', ylabel='HR [bpm]')
            ax.grid(alpha=0.3)
            if i == 0:
                ax.legend()
    save_plot(fig, out / 'best_worst_predictions.png')

    # 3. signed and absolute errors at each recovery time
    time_rows = [{'time_s': t, 'bias': float(np.mean(errors)),
                  'mae': float(np.mean(np.abs(errors))), 'n_recordings': len(errors)}
                 for t, errors in sorted(by_time.items())]
    write_csv(out / 'errors_over_time.csv', time_rows)
    t = [r['time_s'] for r in time_rows]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(t, [r['bias'] for r in time_rows])
    axes[0].axhline(0, linestyle='--', color='gray')
    axes[0].set(ylabel='bias [bpm]', title='Signed error: prediction - target')
    axes[1].plot(t, [r['mae'] for r in time_rows])
    axes[1].set(ylabel='MAE [bpm]', title='Absolute error')
    axes[2].plot(t, [r['n_recordings'] for r in time_rows])
    axes[2].set(xlabel='recovery time [s]', ylabel='count', title='Valid recordings')
    for ax in axes:
        ax.grid(alpha=0.3)
    save_plot(fig, out / 'errors_over_time.png')

    # 4. distributions of decoded physiological parameters
    names = PARAMETERS
    if 'fast_weight' in records[0]:
        names = tuple(k for k in PARAMETERS if k != 'B') + ('tau_fast_s', 'tau_slow_s', 'fast_weight')
    fig, axes = plt.subplots(2, len(names)//2, figsize=(2*len(names), 7))
    for ax, name in zip(axes.flat, names):
        values = [r[name] for r in records]
        ax.hist(values, bins=20, edgecolor='black')
        ax.axvline(np.median(values), linestyle='--', color='gray')
        ax.set(title=name, ylabel='count', xlabel='bpm' if name in PARAMETERS[4:] else ('seconds' if name.startswith('tau_') else 'parameter value'))
    save_plot(fig, out / 'parameter_distributions.png')

    # 5. agreement between measured and predicted hrr
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, seconds in zip(axes, (60, 120)):
        key = f'hrr{seconds}'
        rows = [r for r in records if r[f'{key}_true'] is not None]
        if not rows:
            ax.set_title(f'HRR{seconds}: no valid recordings')
            continue
        x = np.array([r[f'{key}_true'] for r in rows])
        y = np.array([r[f'{key}_pred'] for r in rows])
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        pad = max(1, (hi - lo) * 0.05)
        limits = (lo - pad, hi + pad)
        ax.scatter(x, y, alpha=0.65)
        ax.plot(limits, limits, '--', color='gray', label='perfect prediction')
        ax.set(xlim=limits, ylim=limits, xlabel='measured HRR [bpm]',
               ylabel='predicted HRR [bpm]',
               title=f'HRR{seconds} | MAE {np.abs(y-x).mean():.2f} | n={len(rows)}')
        ax.set_aspect('equal', adjustable='box')
        ax.legend()
        ax.grid(alpha=0.3)
    save_plot(fig, out / 'hrr_agreement.png')
    # initial-state error and physiological parameter dependence
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist([r['initialization_error'] for r in records], bins=20, edgecolor='black')
    axes[0].set(title='Initial-state error', xlabel='predicted HR(0) - target HR(0) [bpm]', ylabel='count')
    axes[1].scatter([r['hr0'] for r in records], [r['d0']-r['hr0'] for r in records], alpha=0.65)
    axes[1].axhline(0, linestyle='--', color='gray')
    axes[1].set(title='Initial demand offset', xlabel='hr0 [bpm]', ylabel='d0 - hr0 [bpm]')
    save_plot(fig, out / 'initialization.png')
    values = np.array([[r[k] for k in names] for r in records], dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        corr = np.corrcoef(values, rowvar=False) if len(values)>1 else np.full((len(names),len(names)),np.nan)
    write_csv(out / 'parameter_correlations.csv', [dict(parameter=name, **{k: float(corr[i,j]) if np.isfinite(corr[i,j]) else None for j,k in enumerate(names)}) for i,name in enumerate(names)])
    fig, ax = plt.subplots(figsize=(8,7))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(range(len(names)), names, rotation=45, ha='right')
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            if np.isfinite(corr[i,j]):
                ax.text(j,i,f'{corr[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title('Pearson correlations (descriptive, not identifiability proof)')
    save_plot(fig, out / 'parameter_correlations.png')
    return subjects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, default=Path('results/runpod/best_model_2.pt'))
    parser.add_argument('--normalizer', type=Path, default=None)
    parser.add_argument('--data-dir', type=Path, default=Path('data/processed_variable'))
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default=None)
    args = parser.parse_args()

    # use the normalizer saved with the selected checkpoint
    suffix = args.checkpoint.stem.removeprefix('best_model') if args.checkpoint.stem.startswith('best_model') else ''
    norm_path = args.normalizer or args.checkpoint.parent / f'normalizer{suffix}.json'
    out = args.output or args.checkpoint.parent / 'analysis' / args.split
    data_path = args.data_dir / f'{args.split}.npz'
    for path in (args.checkpoint, norm_path, data_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    samples = read_dataset(data_path)
    normalizer = json.loads(norm_path.read_text(encoding='utf-8'))
    loader = DataLoader(RecoveryDataset(samples, normalizer), batch_size=args.batch_size,
                        shuffle=False, collate_fn=collate_recovery)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = ODEModel.from_saved_weights(checkpoint['model_state_dict'], normalizer).to(device)
    print(f'device: {device} | split: {args.split} | checkpoint: {args.checkpoint}')

    records, curves, by_time = analyze(model, loader, samples, device)
    write_csv(out / 'recording_metrics.csv', records)
    subjects = make_plots(records, curves, by_time, out)

    # reproduce point-weighted metrics and report recording-weighted metrics too
    n = sum(r['n_points'] for r in records)
    summary = {
        'split': args.split, 'checkpoint': str(args.checkpoint),
        'n_recordings': len(records), 'n_subjects': len(subjects), 'n_points': n,
        'mae': sum(r['mae'] * r['n_points'] for r in records) / n,
        'rmse': float(np.sqrt(sum(r['rmse'] ** 2 * r['n_points'] for r in records) / n)),
        'bias': sum(r['bias'] * r['n_points'] for r in records) / n,
        'mean_recording_mae': float(np.mean([r['mae'] for r in records])),
        'n_hr_max_le_hr0': sum(r['hr_max_minus_hr0'] <= 0 for r in records),
    }
    for seconds in (60, 120):
        key = f'hrr{seconds}'
        errors = [r[f'{key}_error'] for r in records if r[f'{key}_error'] is not None]
        summary[f'{key}_mae'] = float(np.mean(np.abs(errors))) if errors else None
        summary[f'{key}_bias'] = float(np.mean(errors)) if errors else None
        summary[f'{key}_n'] = len(errors)
    # keep all legacy metrics and add separate diagnostics
    summary['initialization_mae'] = float(np.mean([abs(r['initialization_error']) for r in records]))
    summary['initialization_bias'] = float(np.mean([r['initialization_error'] for r in records]))
    summary['max_initialization_consistency_error'] = max(abs(r['initialization_consistency_error']) for r in records)
    for seconds in (60,120):
        key = f'hrr{seconds}'
        errors = [r[f'{key}_shared_baseline_error'] for r in records if r[f'{key}_shared_baseline_error'] is not None]
        summary[f'{key}_shared_baseline_mae'] = float(np.mean(np.abs(errors))) if errors else None
    observed_rows = [r for r in records if r['n_observed_points']]
    observed_n = sum(r['n_observed_points'] for r in observed_rows)
    summary['n_observed_points'] = observed_n if any(r['n_observed_points'] is not None for r in records) else None
    summary['observed_mae'] = sum(r['observed_mae']*r['n_observed_points'] for r in observed_rows)/observed_n if observed_n else None
    summary['observed_rmse'] = float(np.sqrt(sum(r['observed_rmse']**2*r['n_observed_points'] for r in observed_rows)/observed_n)) if observed_n else None
    summary['observed_bias'] = sum(r['observed_bias']*r['n_observed_points'] for r in observed_rows)/observed_n if observed_n else None
    # recording-weighted bias and dynamics diagnostics
    abs_bias = np.asarray([r['absolute_observed_bias'] for r in observed_rows])
    summary['mean_absolute_observed_bias'] = float(abs_bias.mean()) if len(abs_bias) else None
    summary['observed_bias_loss'] = float(np.mean(abs_bias**2)) if len(abs_bias) else None
    summary['observed_bias_abs_gt_5_n'] = int((abs_bias > 5).sum())
    summary['observed_bias_abs_gt_10_n'] = int((abs_bias > 10).sum())
    dynamics = [r['observed_dynamics_loss'] for r in records if r['observed_dynamics_loss'] is not None]
    summary['observed_dynamics_loss'] = float(np.mean(dynamics)) if dynamics else None
    summary['observed_dynamics_pairs'] = sum(r['observed_dynamics_pairs'] for r in records)
    for key in ('tau_d_s', 'tau_fast_s', 'tau_slow_s'):
        if key in records[0]:
            summary[key[:-2] + '_std_s'] = float(np.std([r[key] for r in records]))
    for seconds in (60, 120):
        key = f'hrr{seconds}'
        paired = [r for r in records if r[f'{key}_true'] is not None]
        true = np.asarray([r[f'{key}_true'] for r in paired])
        pred = np.asarray([r[f'{key}_pred'] for r in paired])
        summary[f'{key}_std_ratio'] = float(pred.std()/true.std()) if len(true) > 1 and true.std() > 0 else None
    if len(abs_bias):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(abs_bias, bins=20, edgecolor='black')
        ax.set(xlabel='absolute observed recording bias [bpm]', ylabel='count')
        save_plot(fig, out / 'absolute_observed_bias.png')
    summary['onset_quality_groups'] = {}
    for flag, label in ((True,'flagged'), (False,'unflagged')):
        rows = [r for r in records if r['onset_review'] is flag]
        points = sum(r['n_points'] for r in rows)
        summary['onset_quality_groups'][label] = {'n_recordings':len(rows), 'n_points':points,
            'mae':sum(r['mae']*r['n_points'] for r in rows)/points if points else None}
    (out / 'summary.json').write_text(json.dumps(summary, indent=4, allow_nan=False), encoding='utf-8')
    print(json.dumps(summary, indent=4))
    print('results saved to:', out)


if __name__ == '__main__':
    main()
