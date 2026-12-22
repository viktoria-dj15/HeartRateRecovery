"""Pre-recovery features on unpadded, unnormalized recordings."""
import numpy as np

NAMES = ('slope_10', 'slope_30', 'slope_60', 'peak_minus_hr0',
         'std_60', 'running_seconds', 'mean_60')


def extract(sample):
    t = np.asarray(sample['t_context'], dtype=float)
    x = np.asarray(sample['x_dynamic'], dtype=float)
    if t.ndim != 1 or x.shape != (len(t), 2) or not np.all(t < 0):
        raise ValueError('expected strictly pre-onset time and two context channels')
    effort = x[:, 1] > 0.5
    t, hr = t[effort], x[effort, 0]
    if not len(t) or not np.all(np.diff(t) > 0):
        raise ValueError('expected a time-ordered effort segment')

    def slope(seconds):
        recent = t >= -seconds
        if recent.sum() < 2:
            return 0.0
        centered = t[recent] - t[recent].mean()
        return (centered @ hr[recent]) / (centered @ centered)

    last = hr[t >= -60]
    if not len(last):
        raise ValueError('no effort in final minute')
    values = np.array([slope(10), slope(30), slope(60),
                       hr.max() - sample['hr0'], last.std(),
                       sample['running_duration'], last.mean()])
    if not np.isfinite(values).all():
        raise ValueError('non-finite effort features')
    return values


def relative_intensity(sample):
    """Fractional rise from median pre-effort warmup HR to peak effort HR."""
    x = np.asarray(sample['x_dynamic'], dtype=float)
    effort = x[:, 1] > .5
    first = int(effort.argmax())
    if first < 10:
        return np.nan
    baseline = np.median(x[:first, 0])
    return (x[effort, 0].max() - baseline) / baseline if baseline > 0 else np.nan


def _rows(samples, intensity):
    rows = np.stack([extract(s) for s in samples])
    if intensity:
        rows = np.column_stack((rows, [relative_intensity(s) for s in samples]))
    return rows


def fit(train, intensity=False):
    rows = _rows(train, intensity)
    names = list(NAMES)
    if intensity:
        names.append('relative_intensity')
        if not np.isfinite(rows[:, -1]).any():
            raise ValueError('no usable warmup in training data')
    std = np.nanstd(rows, axis=0)
    return dict(names=names, mean=np.nanmean(rows, axis=0).tolist(),
                std=np.where(std < 1e-6, 1.0, std).tolist())


def transform(samples, stats):
    intensity = tuple(stats['names']) == NAMES + ('relative_intensity',)
    if not intensity and tuple(stats['names']) != NAMES:
        raise ValueError('incompatible effort feature order')
    rows = _rows(samples, intensity)
    if intensity:
        rows[np.isnan(rows[:, -1]), -1] = stats['mean'][-1]
    return ((rows - stats['mean']) / stats['std']).astype(np.float32)
