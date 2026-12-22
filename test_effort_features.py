"""Run from the project root with the processed v5b data."""
import json
from pathlib import Path
import numpy as np
import torch
from ode import effort_features as ef
from ode.ode import ODEModel
from ode.recovery_data import read_dataset, RecoveryDataset, collate_recovery, fit_normalizer
from ode.trainer import Trainer


def test_features():
    t = np.arange(-70, 0)
    sample = dict(t_context=t, x_dynamic=np.column_stack((180 + t, t >= -60)),
                  running_duration=60, hr0=178)
    sample['x_dynamic'][0, 0] = 220  # warmup excluded
    np.testing.assert_allclose(ef.extract(sample), [1, 1, 1, 1, np.std(t[-60:]), 60, 149.5])


def test_models():
    root = Path('data/processed_variable_v5b')
    train = read_dataset(root / 'train.npz')
    val = read_dataset(root / 'val.npz')
    stats = json.loads(json.dumps(ef.fit(train)))
    arr = ef.transform(train, stats)
    assert np.isfinite(arr).all() and np.isfinite(ef.transform(val, stats)).all()
    np.testing.assert_allclose(arr.mean(0), 0, atol=1e-5)
    s = train[0]
    np.testing.assert_array_equal(ef.extract(s), ef.extract(dict(s, y=s['y'] * 0)))
    print('train, val:', len(train), len(val))
    for enabled in (False, True):
        norm = fit_normalizer(train)
        if enabled:
            norm['effort'] = stats
        data = RecoveryDataset(train[:2], norm)
        batch = collate_recovery([data[0], data[1]])
        assert batch['subject_info'].shape == (2, 11 if enabled else 4)
        model = ODEModel(use_engineered_features=enabled)
        assert model.dim_embedding == (24 if enabled else 16)
        trainer = Trainer(model, device='cpu')
        loss = trainer.forward_batch(trainer.prepare_batch(batch))
        loss.backward()
        if enabled:
            grads = [p.grad for p in model.encoder.feature_encoder.parameters()]
            assert all(torch.isfinite(g).all() for g in grads)
            assert sum(g.abs().sum() for g in grads) > 0
        trainer.optimizer.step()
        restored = ODEModel.from_saved_weights(model.state_dict(), norm)
        assert restored.dim_embedding == model.dim_embedding
        print('PASS', model.dim_embedding, 'dimensions, one training step and restore')


if __name__ == '__main__':
    torch.set_num_threads(1)
    test_features()
    test_models()
    old = Path('results/runpod_5')
    if (old / 'best_model.pt').exists():
        weights = torch.load(old / 'best_model.pt', map_location='cpu', weights_only=True)
        model = ODEModel.from_saved_weights(weights['model_state_dict'],
                                            json.loads((old / 'normalizer.json').read_text()))
        print('PASS runpod_5', model.dim_embedding)
