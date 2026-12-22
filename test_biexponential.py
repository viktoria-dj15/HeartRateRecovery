import torch
from ode.ode import ODEModel
from ode.physiological_model import PhysiologicalModel
from ode.ode_solver import solve_ode


def test_mixture():
    times = torch.arange(61, dtype=torch.float64)
    a = torch.ones(3, dtype=times.dtype)
    w = torch.tensor([0., .6, 1.], dtype=times.dtype)
    params = dict(A=a, alpha=a, beta=a, hr_min=60*a, hr_max=210*a)
    ode = PhysiologicalModel(dict(params, tau_fast_s=10*a, tau_slow_s=90*a,
                                  fast_weight=w), 100*a)
    hr, d = solve_ode(ode, 180*a, 175*a, times, step_size=.5)
    expected = 100 + 75*(w[:, None]*torch.exp(-times/10)+(1-w[:, None])*torch.exp(-times/90))
    torch.testing.assert_close(d, expected, rtol=1e-7, atol=1e-6)
    for i, tau in [(0, 90), (2, 10)]:
        one = PhysiologicalModel(dict(params, B=torch.log(60*a/tau)), 100*a)
        single, _ = solve_ode(one, 180*a, 175*a, times, step_size=.5)
        torch.testing.assert_close(hr[i], single[i])


def test_architectures():
    torch.manual_seed(42)
    for features in (False, True):
        for bi in (False, True):
            model = ODEModel(use_engineered_features=features, biexponential=bi)
            args = (torch.randn(2, 11 if features else 4), torch.randn(2, 65, 2),
                    torch.tensor([60, 65]), torch.tensor([172., 181.]), torch.arange(16.))
            out = model(*args)
            assert out['predicted_hr'].shape == out['predicted_d'].shape == (2, 16)
            out['predicted_hr'].mean().backward()
            if bi:
                for key in ('tau_fast_s', 'tau_gap_s', 'fast_weight'):
                    grads = [p.grad for p in model.decoder.ode_parameter_functions[key].parameters()]
                    assert all(torch.isfinite(g).all() for g in grads)
                    assert sum(g.abs().sum() for g in grads) > 0
            restored = ODEModel.from_saved_weights(model.state_dict(), {'effort': {}} if features else {})
            torch.testing.assert_close(restored(*args)['predicted_hr'], out['predicted_hr'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    test_mixture()
    test_architectures()
    print('PASS: analytical mixture, limits, four architectures, gradients and reload')
