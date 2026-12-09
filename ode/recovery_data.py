"""variable-length heart rate recovery data pipeline.
run as python -m ode.recovery_data.
"""
from pathlib import Path
from dataclasses import dataclass
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit

STATIC = ['Age', 'Weight', 'Height', 'Sex']

@dataclass(frozen=True)
class DataConfig:
    dt: int = 1
    walk_speed: float = 5.0
    speed_tol: float = 0.25
    max_gap_s: float = 10.0
    edge_s: float = 5.0
    spike_threshold: float = 12.0
    neighbour_threshold: float = 10.0
    spike_max_gap_s: float = 5.0
    spike_window_s: float = 15.0
    spike_baseline_tol: float = 15.0

    def __post_init__(self):
        if self.dt <= 0 or self.speed_tol < 0 or self.max_gap_s <= 0 or self.edge_s < 0:
            raise ValueError('invalid data configuration')
        if (not np.isfinite([self.spike_threshold, self.neighbour_threshold, self.spike_max_gap_s,
                             self.spike_window_s, self.spike_baseline_tol]).all()
                or self.spike_threshold <= 0 or self.neighbour_threshold < 0 or self.spike_max_gap_s <= 0
                or self.spike_window_s <= 0 or self.spike_baseline_tol < 0):
            raise ValueError('invalid hr spike filter configuration')


def read_physionet(root):
    root = Path(root)
    m = pd.read_csv(root/'subject-info.csv', dtype={'ID':str,'ID_test':str})
    s = pd.read_csv(root/'test_measure.csv', dtype={'ID':str,'ID_test':str})
    m.columns = m.columns.str.strip()
    s.columns = s.columns.str.strip()
    for frame, cols in [(m,['ID','ID_test',*STATIC]),(s,['ID','ID_test','time','Speed','HR'])]:
        if missing := set(cols)-set(frame.columns):
            raise ValueError(f'Missing columns {missing}; found {frame.columns.tolist()}')
    if m['ID_test'].isna().any() or m['ID_test'].duplicated().any():
        raise ValueError('Metadata must have exactly one row per ID_test')
    if m['ID'].isna().any() or s[['ID','ID_test']].isna().any().any():
        raise ValueError('Missing participant/test identifier')
    return m, s


def clean_signal(frame, cols):
    f = frame[cols].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf],np.nan)
    f = f.dropna(subset=['time']).groupby('time',as_index=False).median().sort_values('time')
    return f.reset_index(drop=True)


def detect_phases(f, c):
    """identify the final transition from elevated effort to walking."""
    t = f.time.to_numpy()
    v = f.Speed.to_numpy()
    if len(t) < 3 or not np.isfinite(v).all():
        raise ValueError('missing speed or insufficient samples')
    walk = np.abs(v - c.walk_speed) <= c.speed_tol
    effort = v > c.walk_speed + c.speed_tol
    candidates = np.flatnonzero(effort)
    if not len(candidates):
        raise ValueError('no elevated effort')
    first, last = candidates[0], candidates[-1]
    if last + 1 >= len(t) or not walk[last + 1]:
        raise ValueError('missing or ambiguous recovery onset')
    if t[last + 1] - t[last] > c.max_gap_s:
        raise ValueError('gap at recovery transition')
    if not walk[last + 1:].all():
        raise ValueError('non-uniform walking recovery')
    # keep all recorded context, including tests without a warmup
    return float(t[0]), float(t[first]), float(t[last + 1]), float(t[-1])


def hr_filter_points(f, c):
    """return in-range original hr points and a mask excluding isolated spikes and short repeated deviations."""
    f = f.dropna(subset=['HR'])
    t = f.time.to_numpy()
    h = f.HR.to_numpy()
    valid = (h >= 30) & (h <= 250)  # existing qc range; not a clinical threshold
    t, h = t[valid], h[valid]
    keep = np.ones(len(h), dtype=bool)
    prev, cur, nxt = h[:-2], h[1:-1], h[2:]
    dt = np.diff(t)
    # ignore isolated peaks and dips, not sustained changes
    keep[1:-1] = ~(
        (np.abs(cur - prev) > c.spike_threshold)
        & (np.abs(cur - nxt) > c.spike_threshold)
        & (np.abs(prev - nxt) <= c.neighbour_threshold)
        & (dt[:-1] <= c.spike_max_gap_s)
        & (dt[1:] <= c.spike_max_gap_s)
        & (((cur > prev) & (cur > nxt)) | ((cur < prev) & (cur < nxt)))
    )
    # compare against robust local baselines on both sides, using real time
    # ignore initially flagged points when estimating the local baselines
    # do not filter across the context/recovery boundary
    initial_keep = keep.copy()
    for i in np.flatnonzero(initial_keep):
        lo = np.searchsorted(t, t[i] - c.spike_window_s, side='left')
        hi = np.searchsorted(t, t[i] + c.spike_window_s, side='right')
        left = h[lo:i][initial_keep[lo:i]]
        right = h[i+1:hi][initial_keep[i+1:hi]]
        if len(left) < 3 or len(right) < 3:
            continue
        a, b = np.median(left), np.median(right)
        # a genuine sustained change usually shifts the two baselines apart
        if abs(a - b) > c.spike_baseline_tol:
            continue
        if ((h[i] - a > c.spike_threshold and h[i] - b > c.spike_threshold)
                or (a - h[i] > c.spike_threshold and b - h[i] > c.spike_threshold)):
            keep[i] = False
    return t, h, keep


def interpolate_hr(f, grid, c, audit=None, phase=''):
    """interpolate only within the supplied context or target."""
    t, h, keep = hr_filter_points(f, c)
    if audit is not None:
        audit[f'{phase}_hr_points'] = len(h)
        audit[f'{phase}_hr_spikes_removed'] = int((~keep).sum())
    t, h = t[keep], h[keep]
    if len(t)<2 or grid[0]<t[0]-c.edge_s or grid[-1]>t[-1]+c.edge_s:
        raise ValueError('insufficient HR coverage')
    for a,b in zip(t[:-1],t[1:]):
        if b-a>c.max_gap_s and np.any((grid>a)&(grid<b)):
            raise ValueError('large HR gap')
    return np.interp(grid,t,h).astype(np.float32)


def encode_static(row):
    vals=np.asarray([float(row[k]) for k in STATIC],dtype=np.float32)
    if not np.isfinite(vals).all() or np.any(vals[:3]<=0) or vals[3] not in (0,1):
        raise ValueError('invalid or missing static features')
    return vals


def build_sample(f,row,phases,c,source='physionet',recovery_type='walking',audit=None):
    w, r, e, end = phases
    if not w <= r < e <= end:
        raise ValueError('invalid phase ordering')
    # align both grids to recovery onset; keep all available duration at this resolution
    t_context = -np.arange(1, int(np.floor((e-w)/c.dt + 1e-8))+1)[::-1] * c.dt
    t_recovery = np.arange(int(np.floor((end-e)/c.dt + 1e-8))+1) * c.dt
    if len(t_context) < 2 or len(t_recovery) < 2:
        raise ValueError('insufficient context or recovery points')
    grid, g_y = e + t_context, e + t_recovery
    context = f[(f.time >= w) & (f.time < e)]
    recovery = f[(f.time >= e) & (f.time <= end)]
    # never interpolate an input using hr measurements from recovery
    hr = interpolate_hr(context, grid, c, audit, 'context')
    y = interpolate_hr(recovery, g_y, c, audit, 'recovery')
    if source == 'physionet':
        # speed is only a proxy for the recorded effort regime, not a model feature
        idx = np.searchsorted(context.time.to_numpy(), grid, side='right') - 1
        idx = np.clip(idx, 0, len(context)-1)
        a = (context.Speed.to_numpy()[idx] > c.walk_speed + c.speed_tol).astype(float)
    else:
        a = (grid >= r).astype(float)
    return dict(subject_id=str(row['ID']), workout_id=str(row['ID_test']), source=source,
                recovery_type=recovery_type, x_static=encode_static(row),
                x_dynamic=np.column_stack([hr,a]).astype(np.float32),
                y=y[:,None], t_context=t_context.astype(np.float32),
                t_recovery=t_recovery.astype(np.float32), warmup_duration=r-w,
                running_duration=e-r, recovery_duration=end-e)


def load_physionet(root,c):
    meta,signals=read_physionet(root)
    groups={k:g for k,g in signals.groupby('ID_test',sort=False)}
    samples=[]
    audit=[]
    for _,row in meta.iterrows():
        item={'ID':row.ID,'ID_test':row.ID_test,'status':'rejected','reason':''}
        try:
            g=groups.get(row.ID_test)
            if g is None or set(g.ID)!={row.ID}:
                raise ValueError('missing signal or ID mismatch')
            f=clean_signal(g,['time','Speed','HR'])
            phases=detect_phases(f,c)
            w,r,e,end=phases
            item.update(warmup_s=r-w,running_s=e-r,recovery_s=end-e,recovery_start_s=e)
            samples.append(build_sample(f,row,phases,c,audit=item))
            item['status']='accepted'
        except (ValueError,TypeError) as exc:
            item['reason']=str(exc)
        audit.append(item)
    return samples,pd.DataFrame(audit)


def load_polar(root,c):
    """load canonical csv recordings (Time_s, HR), not raw polar exports.
    sex accepts f/m or 1/0. recovery_end_s is the exclusive stop time.
    """
    root=Path(root)
    meta=pd.read_csv(root/'metadata.csv',dtype={'ID':str,'ID_test':str})
    required={'ID','ID_test',*STATIC,'filename','warmup_start_s','running_start_s','recovery_start_s','recovery_end_s','recovery_type'}
    if missing:=required-set(meta.columns):
        raise ValueError(f'Missing Polar columns {missing}')
    if meta.ID_test.isna().any() or meta.ID_test.duplicated().any():
        raise ValueError('Invalid Polar ID_test')
    samples=[]
    audit=[]
    for _,row in meta.iterrows():
        item={'ID':row.ID,'ID_test':row.ID_test,'status':'rejected','reason':''}
        try:
            if pd.isna(row.ID):
                raise ValueError('missing ID')
            row=row.copy()
            row['Sex']={'F':1,'M':0,'1':1,'0':0,'1.0':1,'0.0':0}.get(str(row.Sex).strip().upper(),np.nan)
            f=pd.read_csv(root/'recordings'/str(row.filename)).rename(columns={'Time_s':'time'})
            f=clean_signal(f,['time','HR'])
            phases=tuple(float(row[k]) for k in ['warmup_start_s','running_start_s','recovery_start_s','recovery_end_s'])
            if not np.isfinite(phases).all():
                raise ValueError('invalid phase times')
            w,r,e,stop = phases
            # stop is exclusive, so 360 to 540 yields 180 target points at 1 hz
            end = min(float(f.time.max()), e + (int(np.ceil((stop-e)/c.dt - 1e-8))-1)*c.dt)
            phases = w,r,e,end
            item.update(warmup_s=r-w,running_s=e-r,recovery_s=stop-e,recovery_start_s=e)
            recovery_type=str(row.recovery_type).strip().lower()
            if recovery_type not in ('walking','sitting','standing'):
                raise ValueError('unknown recovery type')
            samples.append(build_sample(f,row,phases,c,'polar',recovery_type,audit=item))
            item['status']='accepted'
        except (ValueError,TypeError,KeyError,OSError) as exc:
            item['reason']=str(exc)
        audit.append(item)
    return samples,pd.DataFrame(audit)


def split_by_subject(samples,seed=42):
    groups=np.array([s['subject_id'] for s in samples])
    idx=np.arange(len(samples))
    if len(set(groups))<4:
        raise ValueError('Too few accepted subjects for train/val/test; inspect audit')
    train,temp=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=seed).split(idx,groups=groups))
    v,t=next(GroupShuffleSplit(n_splits=1,test_size=.50,random_state=seed).split(temp,groups=groups[temp]))
    return {k:[samples[i] for i in ids] for k,ids in [('train',train),('val',temp[v]),('test',temp[t])]}


def fit_normalizer(train):
    static=np.stack([s['x_static'][:3] for s in train])
    hr=np.concatenate([s['x_dynamic'][:,0] for s in train])
    return {'static_mean':static.mean(0).tolist(),'static_std':np.maximum(static.std(0),1e-6).tolist(),
            'hr_mean':float(hr.mean()),'hr_std':float(max(hr.std(),1e-6))}


class RecoveryDataset(Dataset):
    def __init__(self,samples,normalizer):
        self.samples=samples
        self.norm=normalizer
    def __len__(self):
        return len(self.samples)
    def __getitem__(self,i):
        s=self.samples[i]
        n=self.norm
        x=s['x_dynamic'].copy()
        st=s['x_static'].copy()
        x[:,0]=(x[:,0]-n['hr_mean'])/n['hr_std']
        st[:3]=(st[:3]-n['static_mean'])/n['static_std']
        y=(s['y']-n['hr_mean'])/n['hr_std']
        return {**{k:torch.as_tensor(v,dtype=torch.float32) for k,v in {'x_static':st,'x_dynamic':x,'y':y,'y_bpm':s['y'],
                't_context':s['t_context'],'t_recovery':s['t_recovery']}.items()},
                **{k:s[k] for k in ['subject_id','workout_id','source','recovery_type']}}


def collate_recovery(items):
    """pad only within a batch and return true for valid time steps."""
    from torch.nn.utils.rnn import pad_sequence
    lengths = torch.tensor([len(s['x_dynamic']) for s in items], dtype=torch.long)
    target_lengths = torch.tensor([len(s['y']) for s in items], dtype=torch.long)
    batch = {'x_static': torch.stack([s['x_static'] for s in items]),
             'input_lengths': lengths, 'target_lengths': target_lengths}
    for key in ('x_dynamic', 'y', 'y_bpm', 't_context', 't_recovery'):
        batch[key] = pad_sequence([s[key] for s in items], batch_first=True)
    batch['input_mask'] = torch.arange(batch['x_dynamic'].shape[1])[None,:] < lengths[:,None]
    batch['target_mask'] = torch.arange(batch['y'].shape[1])[None,:] < target_lengths[:,None]
    # ode solvers need a shared strictly increasing grid, not padded timestamps
    longest = int(target_lengths.argmax())
    batch['t_recovery_grid'] = items[longest]['t_recovery'].clone()
    for s in items:
        if not torch.equal(s['t_recovery'], batch['t_recovery_grid'][:len(s['t_recovery'])]):
            raise ValueError('recovery grids must share the same sampling interval')
    for key in ('subject_id','workout_id','source','recovery_type'):
        batch[key] = [s[key] for s in items]
    # adapt the batch to the ode model interface
    # remove the redundant heart rate dimension
    target_hr = batch['y_bpm'].squeeze(-1)

    # adapt the batch to the ode model interface
    batch.update({
        'subject_info': batch['x_static'],
        'history': batch['x_dynamic'],
        'history_lengths': batch['input_lengths'],
        'hr0': target_hr[:, 0].clone(),
        'recovery_times': batch['t_recovery_grid'],
        'target_hr': target_hr,
        'recovery_mask': batch['target_mask']
    })

    return batch




def masked_mse(prediction, target, mask):
    """average over valid time points; padding never contributes to the loss."""
    if prediction.shape != target.shape or mask.shape != target.shape[:2]:
        raise ValueError('incompatible prediction, target or mask shapes')
    return (prediction[mask] - target[mask]).square().mean()


def make_dataloaders(splits, normalizer, batch_size=32, seed=42):
    return {k: DataLoader(RecoveryDataset(v,normalizer), batch_size=batch_size,
                         shuffle=k=='train', collate_fn=collate_recovery,
                         generator=torch.Generator().manual_seed(seed)) for k,v in splits.items()}


SEQUENCE_KEYS = ('x_dynamic','y','t_context','t_recovery')


def save_dataset(samples, path):
    """save variable-length arrays as flat numeric arrays plus offsets, without pickle."""
    path = Path(path)
    if not samples:
        if path.exists():
            path.unlink()
        return
    arrays = {k: np.asarray([s[k] for s in samples]) for k in samples[0] if k not in SEQUENCE_KEYS}
    for key in SEQUENCE_KEYS:
        values = [s[key] for s in samples]
        arrays[key] = np.concatenate(values, axis=0)
        arrays[key+'_offsets'] = np.r_[0,np.cumsum([len(v) for v in values],dtype=np.int64)]
    np.savez_compressed(path, **arrays)


def read_dataset(path):
    with np.load(path,allow_pickle=False) as z:
        if 'y_offsets' not in z.files:
            raise ValueError('old fixed-length dataset; rerun preprocessing')
        arrays = {k:z[k] for k in z.files}
    rows = []
    for i in range(len(arrays['x_static'])):
        s = {k:v[i] for k,v in arrays.items() if k not in SEQUENCE_KEYS and not k.endswith('_offsets')}
        for k in SEQUENCE_KEYS:
            lo,hi = arrays[k+'_offsets'][i:i+2]
            s[k] = arrays[k][lo:hi]
        rows.append(s)
    return rows


def plot_filtered_samples(root, samples, audit, c, out, n):
    """plot accepted tests with the most flagged points first."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    accepted = audit[audit.status == 'accepted'].copy()
    accepted['total_removed'] = (accepted['context_hr_spikes_removed']
                                 + accepted['recovery_hr_spikes_removed'])
    selected = accepted.sort_values('total_removed', ascending=False).head(n)
    _, signals = read_physionet(root)
    lookup = {s['workout_id']: s for s in samples}
    groups = {k:g for k,g in signals[signals.ID_test.isin(selected.ID_test)].groupby('ID_test')}
    for i, (_, row) in enumerate(selected.iterrows(), 1):
        sample = lookup[row.ID_test]
        f = clean_signal(groups[row.ID_test], ['time','Speed','HR'])
        w, _, e, end = detect_phases(f, c)
        fig, ax = plt.subplots(figsize=(12, 4.5))
        segments = [
            (f[(f.time >= w) & (f.time < e)], sample['t_context'], sample['x_dynamic'][:,0]),
            (f[(f.time >= e) & (f.time <= end)], sample['t_recovery'], sample['y'][:,0]),
        ]
        for j, (part, grid, filtered) in enumerate(segments):
            t, h, keep = hr_filter_points(part, c)
            ax.plot(t-e, h, color='0.65', linewidth=1, marker='.', markersize=2,
                    label='original hr (in qc range)' if j == 0 else None)
            ax.plot(grid, filtered, color='tab:blue', linewidth=1.5,
                    label='filtered + interpolated hr' if j == 0 else None)
            ax.scatter(t[~keep]-e, h[~keep], color='tab:red', marker='x', s=40,
                       label='ignored spike' if j == 0 else None, zorder=3)
        ax.axvline(0, linestyle='--', color='black', linewidth=1, label='recovery onset')
        ax.set(title=f"ID {row.ID} | test {row.ID_test} | ignored: {int(row.total_removed)}",
               xlabel='time relative to recovery [s]', ylabel='hr [bpm]')
        ax.legend()
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(out/f'test_{i:02d}.png', dpi=150)
        plt.close(fig)
    print('Filter plots:', out, '| generated:', len(selected))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/raw/physionet'))
    p.add_argument('--out',type=Path,default=Path('data/processed_variable'))
    p.add_argument('--dt',type=int,default=1)
    p.add_argument('--max-gap-s',type=float,default=10.0)
    p.add_argument('--polar-root',type=Path)
    p.add_argument('--plot-samples',type=int,default=0)
    p.add_argument('--spike-threshold',type=float,default=12.0)
    p.add_argument('--neighbour-threshold',type=float,default=10.0)
    p.add_argument('--spike-max-gap-s',type=float,default=5.0)
    p.add_argument('--spike-window-s',type=float,default=15.0)
    p.add_argument('--spike-baseline-tol',type=float,default=15.0)
    args=p.parse_args()
    if args.plot_samples < 0:
        p.error('--plot-samples must be nonnegative')
    c=DataConfig(dt=args.dt,max_gap_s=args.max_gap_s,
                 spike_threshold=args.spike_threshold,
                 neighbour_threshold=args.neighbour_threshold,
                 spike_max_gap_s=args.spike_max_gap_s,
                 spike_window_s=args.spike_window_s,
                 spike_baseline_tol=args.spike_baseline_tol)
    args.out.mkdir(parents=True,exist_ok=True)
    samples,audit=load_physionet(args.root,c)
    audit.to_csv(args.out/'physionet_audit.csv',index=False)
    print(audit.groupby(['status','reason']).size().to_string())
    print('Accepted',len(samples))
    if not samples:
        raise SystemExit('No samples accepted. Inspect audit; do not invent missing data.')
    splits=split_by_subject(samples)
    norm=fit_normalizer(splits['train'])
    for k,v in splits.items():
        save_dataset(v,args.out/f'{k}.npz')
        print(k,len(v),'tests;',len(set(s['subject_id'] for s in v)),'subjects')
    (args.out/'normalizer.json').write_text(json.dumps(norm,indent=2))
    (args.out/'config.json').write_text(json.dumps(vars(c),indent=2))
    if args.polar_root:
        polar,pa=load_polar(args.polar_root,c)
        pa.to_csv(args.out/'polar_audit.csv',index=False)
        save_dataset(polar,args.out/'polar.npz')
        print('Polar accepted',len(polar))
    if args.plot_samples:
        plot_filtered_samples(args.root,samples,audit,c,args.out/'hr_filter_plots',args.plot_samples)
    batch=next(iter(make_dataloaders(splits,norm)['train']))
    print({k:tuple(v.shape) for k,v in batch.items() if torch.is_tensor(v)})

if __name__=='__main__':
    main()
