"""audit eligible observed pairs and hrr anchors before training; train/val only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ode import config
from ode.loss import multiscale_dynamics_loss, hrr_anchor_loss


def audit_split(path):
    rows = []
    with np.load(path, allow_pickle=False) as data:
        required = ('t_recovery', 't_recovery_offsets', 'recovery_observed_mask',
                    'recovery_observed_mask_offsets', 'workout_id')
        missing = [key for key in required if key not in data.files]
        if missing:
            raise ValueError(f'{path}: missing keys {missing}; use the existing observed-mask dataset')
        times_flat = data['t_recovery']
        times_offsets = data['t_recovery_offsets']
        observed_flat = data['recovery_observed_mask']
        observed_offsets = data['recovery_observed_mask_offsets']
        ids = data['workout_id']
        if len(times_offsets) != len(ids) + 1 or len(observed_offsets) != len(ids) + 1:
            raise ValueError(f'{path}: inconsistent offsets')
        for i, workout_id in enumerate(ids):
            lo, hi = times_offsets[i:i+2]
            times = torch.as_tensor(times_flat[lo:hi], dtype=torch.float32).reshape(-1)
            lo, hi = observed_offsets[i:i+2]
            observed = torch.as_tensor(observed_flat[lo:hi], dtype=torch.bool).reshape(1, -1)
            if observed.shape[1] != times.numel() or not observed[:, 1:].any():
                raise ValueError(f'{workout_id}: invalid observation mask')
            # loss eligibility depends only on the mask and time grid
            zeros = torch.zeros_like(observed, dtype=torch.float32)
            _, _, counts = multiscale_dynamics_loss(zeros, zeros, observed, times, return_details=True)
            _, _, anchors, offsets = hrr_anchor_loss(zeros, zeros, observed, times, return_details=True)
            row = {'workout_id': str(workout_id), 'observed_future_points': int(observed[:, 1:].sum())}
            for k, scale in enumerate(config.DYNAMICS_SCALES):
                row[f'pairs_{scale}s'] = int(counts[0, k])
            for k, anchor in enumerate(config.HRR_TIMES):
                row[f'hrr_{anchor}s_available'] = bool(anchors[0, k])
                row[f'hrr_{anchor}s_selected_time'] = float(anchor + offsets[0, k]) if anchors[0, k] else None
            rows.append(row)
    if not rows:
        raise ValueError(f'{path}: empty dataset')
    summary = {'recordings': len(rows), 'dynamics': {}, 'hrr': {}}
    for scale in config.DYNAMICS_SCALES:
        a = np.array([r[f'pairs_{scale}s'] for r in rows])
        summary['dynamics'][str(scale)] = {
            'total_pairs': int(a.sum()), 'recordings_without_pairs': int((a == 0).sum()),
            'recordings_with_fewer_than_10_pairs': int((a < 10).sum()),
            'coverage_percent': float(100 * (a > 0).mean()),
            'min_pairs': int(a.min()), 'median_pairs': float(np.median(a)), 'max_pairs': int(a.max())}
    for anchor in config.HRR_TIMES:
        selected = [r[f'hrr_{anchor}s_selected_time'] for r in rows if r[f'hrr_{anchor}s_available']]
        summary['hrr'][str(anchor)] = {
            'available': len(selected), 'missing': len(rows) - len(selected),
            'coverage_percent': 100 * len(selected) / len(rows),
            'exact_anchor': sum(t == anchor for t in selected),
            'mean_absolute_time_offset_s': float(np.mean(np.abs(np.array(selected)-anchor))) if selected else None}
    summary['recordings_without_any_scale'] = sum(not any(r[f'pairs_{s}s'] for s in config.DYNAMICS_SCALES) for r in rows)
    summary['recordings_without_any_hrr_anchor'] = sum(not any(r[f'hrr_{a}s_available'] for a in config.HRR_TIMES) for r in rows)
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data/processed_variable_v5b')
    parser.add_argument('--output', default='results/v55_coverage')
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    for split in ('train', 'val'):
        report[split], rows = audit_split(Path(args.data_dir) / f'{split}.npz')
        with (output / f'{split}_coverage.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print(f'results saved to: {output}')


if __name__ == '__main__':
    main()
