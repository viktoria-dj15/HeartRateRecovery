"""diagnose recovery onset without modifying data or model weights."""
import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ode.recovery_data import (
    DataConfig, read_physionet, read_dataset, clean_signal,
    detect_phases, hr_filter_points
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('data/raw/physionet'))
    p.add_argument('--data-dir', type=Path, default=Path('data/processed_variable'))
    p.add_argument('--split', choices=['train', 'val'], default='val')
    p.add_argument('--output', type=Path, default=Path('results/runpod_4/onset_audit'))
    p.add_argument('--top', type=int, default=10)
    args = p.parse_args()

    config_path = args.data_dir / 'config.json'
    if not config_path.is_file():
        raise FileNotFoundError(f'missing preprocessing config: {config_path}')
    raw_config = json.loads(config_path.read_text())
    names = {f.name for f in fields(DataConfig)}
    c = DataConfig(**{k: v for k, v in raw_config.items() if k in names})

    samples = read_dataset(args.data_dir / f'{args.split}.npz')
    _, signals = read_physionet(args.root)
    groups = dict(tuple(signals.groupby('ID_test', sort=False)))
    out = args.output / args.split
    out.mkdir(parents=True, exist_ok=True)
    rows, plots = [], {}

    for s in samples:
        key = str(s['workout_id'])
        row = {'workout_id': key, 'subject_id': str(s['subject_id'])}
        try:
            f = clean_signal(groups[key], ['time', 'Speed', 'HR'])
            w, _, e, end = detect_phases(f, c)
            context = f[(f.time >= w) & (f.time < e)]
            recovery = f[(f.time >= e) & (f.time <= end)]
            t, h, keep = hr_filter_points(recovery, c)
            tr, hr = t[keep], h[keep]
            tc = np.asarray(s['t_context'])
            xc = np.asarray(s['x_dynamic'])[:, 0]
            ty = np.asarray(s['t_recovery'])
            y = np.asarray(s['y']).reshape(-1)
            hr0 = float(y[0])
            at_onset = f.loc[f.time == e, 'HR']
            raw_hr0 = float(at_onset.iloc[0]) if len(at_onset) else np.nan
            past = xc[(tc >= -5) & (tc < 0)]
            recent = float(np.median(past)) if len(past) else np.nan
            early = y[(ty > 0) & (ty <= 10)]
            early_rise = float(np.max(early) - hr0) if len(early) else np.nan
            row.update(
                recovery_start_s=e,
                hr0_processed=hr0,
                hr0_raw=raw_hr0,
                first_kept_recovery_time_s=float(tr[0]-e) if len(tr) else np.nan,
                first_kept_recovery_hr=float(hr[0]) if len(hr) else np.nan,
                context_last_hr=float(xc[-1]),
                context_median_last_5s=recent,
                onset_minus_context_median=hr0-recent,
                max_rise_first_10s=early_rise,
                onset_not_directly_observed=not bool(np.isfinite(raw_hr0) and 30 <= raw_hr0 <= 250),
                review_boundary=bool(abs(hr0-recent)>15 or early_rise>15),
                status='ok'
            )
            plots[key] = (f, e, tc, xc, ty, y)
        except (KeyError, ValueError, IndexError) as exc:
            row.update(status=str(exc))
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out / 'onset_audit.csv', index=False)
    ok = df[df.status == 'ok'].copy()
    if ok.empty:
        raise ValueError('no recordings available for audit; inspect onset_audit.csv')
    ok['review_score'] = np.maximum(
        ok.onset_minus_context_median.abs(), ok.max_rise_first_10s.clip(lower=0)
    )
    selected = ok.sort_values('review_score', ascending=False).head(max(args.top, 0))
    # always inspect the examples identified in the v4 validation plots, if present
    if args.split == 'val':
        selected = pd.concat([selected, ok[ok.workout_id.isin(['542_1', '195_1', '417_1'])]])
        selected = selected.drop_duplicates('workout_id')
    for key in selected.workout_id:
        f, e, tc, xc, ty, y = plots[key]
        raw = f[(f.time >= e-30) & (f.time <= e+30)]
        fig, (ax, av) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        ax.plot(raw.time-e, raw.HR, 'o-', label='raw HR (duplicate times aggregated)')
        ax.plot(tc, xc, label='processed context')
        ax.plot(ty, y, '--', label='processed recovery')
        ax.scatter([0], [y[0]], zorder=5, label='model hr0')
        ax.set_ylabel('HR [bpm]')
        ax.legend()
        av.plot(raw.time-e, raw.Speed, '.-')
        av.set_ylabel('Speed')
        av.set_xlabel('time relative to recovery onset [s]')
        for a in (ax, av):
            a.axvline(0, color='black', linestyle=':')
            a.set_xlim(-30, 30)
            a.grid(alpha=.25)
        fig.suptitle(f'Workout {key}')
        fig.tight_layout()
        fig.savefig(out / f'onset_{key}.png', dpi=150)
        plt.close(fig)

    print(f'Recordings audited: {len(ok)}/{len(df)}')
    print(f'No valid raw HR at onset: {int(ok.onset_not_directly_observed.sum())}')
    print(f'Boundary flagged for review: {int(ok.review_boundary.sum())}')
    print(selected[['workout_id', 'hr0_processed', 'hr0_raw',
                    'context_median_last_5s', 'max_rise_first_10s']].to_string(index=False))
    print('Saved:', out)


if __name__ == '__main__':
    main()
