from pathlib import Path
import numpy as np
import torch
from ode import effort_features as ef
from ode.recovery_data import read_dataset, fit_normalizer, RecoveryDataset, collate_recovery
from ode.ode import ODEModel
from ode.trainer import Trainer
from ode.training_terms import TimeWeights, spread_penalty


def test_terms():
    t = torch.arange(61.)
    r = torch.ones(4, 61)
    r[:, 31:] *= 5
    r[:, 0] = 500
    mask = torch.ones_like(r, dtype=torch.bool)
    mask[:, 10] = False
    r[:, 10] = float('nan')
    weights = TimeWeights('cpu')
    assert weights.correction(r, r * 0, mask, t).item() == 0
    weights.finish()
    assert weights.weights[2] > 1 > weights.weights[0]
    assert weights.weights[3] == 1
    assert weights.correction(r, r * 0, mask, t).item() > 0
    offset = torch.tensor([0., .1], requires_grad=True)
    penalty = spread_penalty(dict(d0=offset, B=offset), torch.zeros(2))
    penalty.backward()
    assert offset.grad[0] > 0 > offset.grad[1]
    assert spread_penalty(dict(d0=offset, B=offset), torch.zeros(1)) == 0


def test_pipeline():
    root = Path('data/processed_variable_v5b')
    train, val = [read_dataset(root / (split + '.npz')) for split in ('train', 'val')]
    norm = fit_normalizer(train)
    norm['effort'] = ef.fit(train, intensity=True)
    features = ef.transform(train, norm['effort'])
    assert features.shape == (444, 8) and np.isfinite(features).all()
    assert abs(features[:, -1].mean()) < 1e-5
    assert np.isfinite(ef.transform(val, norm['effort'])).all()
    no_warmup = next(i for i,s in enumerate(train) if np.isnan(ef.relative_intensity(s)))
    assert features[no_warmup, -1] == 0
    sample = dict(x_dynamic=np.array([[100., 0.]] * 10 + [[160., 1.]]))
    assert ef.relative_intensity(sample) == .6
    for size in (7, 8):
        m = ODEModel(use_engineered_features=True, effort_dim=size, biexponential=True)
        restored = ODEModel.from_saved_weights(m.state_dict(), {'effort': ef.fit(train, intensity=size == 8)})
        assert restored.encoder.info_dim == size + 4

    def batch(samples):
        ds = RecoveryDataset(samples[:4], norm)
        b = collate_recovery([ds[i] for i in range(4)])
        for k in ('target_hr', 'recovery_mask', 'recovery_observed_mask'):
            b[k] = b[k][:, :61]
        b['recovery_times'] = b['recovery_times'][:61]
        return b

    trainer = Trainer(m, device='cpu')
    a, b = batch(train), batch(val)
    for _ in range(2):
        assert np.isfinite(trainer.train_epoch([a]))
        prev = trainer.time_weights.weights.clone()
        assert np.isfinite(trainer.validate_epoch([b]))
        assert torch.equal(prev, trainer.time_weights.weights)
    assert trainer.history['time_weights'][0] != trainer.history['time_weights'][1]
    assert trainer.history['train_spread_penalty'][0] >= 0
    print('PASS', trainer.history['time_weights'][1], trainer.history['train_spread_penalty'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(42)
    test_terms()
    test_pipeline()
