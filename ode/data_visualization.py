"""visual checks for variable-length recovery data."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    from .recovery_data import read_physionet, read_dataset
except ImportError:
    from recovery_data import read_physionet, read_dataset


def save(fig,out,name):
    fig.tight_layout()
    fig.savefig(out/name,dpi=160)
    plt.close(fig)


def plot_raw(meta,signals,out,test_id):
    g=signals[signals.ID_test==test_id].sort_values('time')
    if g.empty:
        raise ValueError(f'Unknown test {test_id}')
    fig,ax=plt.subplots()
    ax.plot(g.time,g.HR,label='HR')
    ax.set(xlabel='Elapsed time (s)',ylabel='HR (BPM)',title=f'Raw test {test_id}')
    other=ax.twinx()
    other.step(g.time,g.Speed,where='post',color='tab:orange',alpha=.7,label='Speed (QC only)')
    other.set_ylabel('Speed (km/h)')
    ax.legend(loc='upper left')
    other.legend(loc='upper right')
    save(fig,out,'01_raw_test.png')
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for ax,k in zip(axes.flat,['Age','Weight','Height','Sex']):
        v=pd.to_numeric(meta[k],errors='coerce').dropna()
        if k=='Sex':
            v.value_counts().sort_index().plot.bar(ax=ax)
            ax.set_xticklabels(['F' if i==1 else 'M' if i==0 else str(i) for i in sorted(v.unique())],rotation=0)
        else:
            ax.hist(v,bins=25)
        ax.set(title=k,ylabel='Tests')
    save(fig,out,'02_metadata.png')


def plot_audit(a,out):
    fig,ax=plt.subplots()
    a.status.value_counts().plot.bar(ax=ax)
    ax.set(ylabel='Tests',title='Preprocessing outcomes')
    save(fig,out,'03_acceptance.png')
    reasons=a.loc[a.status=='rejected','reason'].value_counts()
    if len(reasons):
        fig,ax=plt.subplots(figsize=(9,5))
        reasons.sort_values().plot.barh(ax=ax)
        ax.set(xlabel='Tests',title='Rejection reasons')
        save(fig,out,'04_rejections.png')
    cols=[k for k in ['warmup_s','running_s','recovery_s'] if k in a]
    if cols:
        fig,axes=plt.subplots(1,len(cols),figsize=(4*len(cols),4),squeeze=False)
        for ax,k in zip(axes.flat,cols):
            ax.hist(a[k].dropna(),bins=30)
            ax.axvline(180,linestyle='--',label='180 s')
            ax.set(title=k,xlabel='Seconds',ylabel='Tests')
            ax.legend()
        save(fig,out,'05_phase_durations.png')


def plot_processed(samples, out, test_id=None):
    # use the requested test when available in the selected split
    s = next((x for x in samples if x['workout_id']==test_id), samples[0])
    if test_id is not None and s['workout_id'] != test_id:
        print(f'test {test_id} not in selected split; showing {s["workout_id"]}')
    t, ty = s['t_context'], s['t_recovery']
    hr, activity, y = s['x_dynamic'][:,0], s['x_dynamic'][:,1], s['y'][:,0]
    fig, axes = plt.subplots(2,1,sharex=True,figsize=(10,6),gridspec_kw={'height_ratios':[3,1]})
    axes[0].plot(t,hr,label='Observed HR')
    axes[0].plot(ty,y,label='Target HR (not input)')
    axes[0].set(ylabel='BPM',title=f"Full test {s['workout_id']}")
    axes[0].legend()
    axes[1].step(t,activity,where='post')
    axes[1].set(xlabel='Seconds relative to recovery onset',ylabel='Activity',yticks=[0,1],yticklabels=['Low effort','High effort'])
    for ax in axes:
        ax.axvline(0,ls='--',color='gray',label='Recovery onset')
    save(fig,out,'06_processed_test.png')

    # align real recovery times; nan is only a plotting placeholder, never a measurement
    longest = max(samples,key=lambda x:len(x['t_recovery']))
    time = longest['t_recovery']
    curves = np.full((len(samples),len(time)),np.nan)
    for i,x in enumerate(samples):
        n = len(x['y'])
        if not np.array_equal(x['t_recovery'],time[:n]):
            raise ValueError('inconsistent recovery time grids')
        curves[i,:n] = x['y'][:,0]
    count = np.isfinite(curves).sum(axis=0)
    q = np.nanpercentile(curves,[25,50,75],axis=0)
    fig,axes = plt.subplots(2,1,sharex=True,figsize=(9,7),gridspec_kw={'height_ratios':[3,1]})
    for curve in curves[:50]:
        axes[0].plot(time,curve,alpha=.12,color='tab:blue')
    axes[0].fill_between(time,q[0],q[2],alpha=.2,label='IQR')
    axes[0].plot(time,q[1],label='Median')
    axes[0].set(ylabel='HR (BPM)',title='Observed recovery curves (available tests at each time)')
    axes[0].legend()
    axes[1].step(time,count,where='post')
    axes[1].set(xlabel='Recovery time (s)',ylabel='Tests available')
    save(fig,out,'07_recovery_curves.png')

    # check how the 3-3-3 experiment compares with the training distribution
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,key,reference in [(axes[0],'t_context',360),(axes[1],'t_recovery',180)]:
        lengths = [len(x[key]) for x in samples]
        dt = float(time[1]-time[0])
        ax.hist(np.array(lengths)*dt,bins=25)
        ax.axvline(reference,ls='--',label=f'Polar: {reference} s')
        ax.set(xlabel='Sampled duration (s)',ylabel='Tests',title=key)
        ax.legend()
    save(fig,out,'08_sequence_lengths.png')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/raw/physionet'))
    p.add_argument('--processed',type=Path,default=Path('data/processed_variable'))
    p.add_argument('--out',type=Path,default=Path('figures'))
    p.add_argument('--test-id')
    p.add_argument('--split',choices=['train','val','test','polar'],default='train')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    m,s=read_physionet(a.root)
    raw_id = a.test_id if a.test_id in set(s.ID_test) else str(s.ID_test.iloc[0])
    plot_raw(m,s,a.out,raw_id)
    audit=a.processed/('polar_audit.csv' if a.split=='polar' else 'physionet_audit.csv')
    if audit.exists():
        plot_audit(pd.read_csv(audit),a.out)
    path=a.processed/f'{a.split}.npz'
    if path.exists():
        samples=read_dataset(path)
        plot_processed(samples,a.out,a.test_id)
    else:
        print('No processed dataset yet; raw plots and available audit generated.')
    print('Figures:',a.out.resolve())

if __name__=='__main__':
    main()
