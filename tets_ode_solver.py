import argparse
import torch
from ode.physiological_model import PhysiologicalModel
from ode.ode_solver import solve_ode


def main(plot=False):
    # synthetic initial hr and parameters from the previous decoder test
    values = {
        'A': [0.4307, 0.4990, 0.4477],
        'B': [2.6167, 2.5840, 2.4624],
        'alpha': [1.0680, 1.1777, 1.1672],
        'beta': [1.1259, 1.1342, 1.2394],
        'hr_min': [70.1911, 70.0714, 68.1231],
        'hr_max': [172.4700, 173.5327, 172.6575],
    }
    params = {k: torch.tensor(v, requires_grad=True) for k, v in values.items()}
    hr0 = torch.tensor([160., 155., 165.])
    d0 = torch.tensor([133.3537, 128.0427, 129.1231], requires_grad=True)
    recovery = torch.tensor([86.6589, 92.7572, 90.5615], requires_grad=True)
    model = PhysiologicalModel(params, recovery)
    times = torch.arange(181, dtype=hr0.dtype)

    # test output shape and initial conditions
    hr, demand = solve_ode(model, hr0, d0, times)
    assert hr.shape == demand.shape == (3, 181)
    torch.testing.assert_close(hr[:, 0], hr0)
    torch.testing.assert_close(demand[:, 0], d0)
    assert (hr[:, -1] < hr0).all()

    # compare demand against its analytic solution and check convergence
    with torch.no_grad():
        exact = recovery[:, None] + (d0 - recovery)[:, None] * torch.exp(
            -torch.exp(params['B'])[:, None] * times[None, :] / 60)
        torch.testing.assert_close(demand, exact, atol=0.01, rtol=0)
        ref_hr, ref_d = solve_ode(model, hr0, d0, times, step_size=0.125)
        for step in (1., 0.5, 0.25):
            h, d = solve_ode(model, hr0, d0, times, step_size=step)
            print(f'step {step:g} s: max hr difference = {(h-ref_hr).abs().max():.6f} bpm; '
                  f'max d difference = {(d-ref_d).abs().max():.6f}')
        torch.testing.assert_close(hr, ref_hr, atol=0.05, rtol=0)

    # verify gradients through integration, using hr alone as the objective
    loss = (hr[:, 1:] - 100.).square().mean()
    loss.backward()
    for p in (*params.values(), d0, recovery):
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert (p.grad.abs() > 0).all()

    print('HR shape:', hr.shape)
    for t in (0, 30, 60, 120, 180):
        print(f'HR at {t} s:', hr[:, t].detach().tolist())
    print('PASS: shapes, initial states, analytic demand, convergence and gradients')

    # optional figure; detach only after solving and backpropagation
    if plot:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 7))
        for i in range(hr.shape[0]):
            axes[0].plot(times.numpy(), hr[i].detach().numpy(), label=f'test {i+1}')
            axes[1].plot(times.numpy(), demand[i].detach().numpy(), label=f'test {i+1}')
        axes[0].set_ylabel('HR [bpm]')
        axes[1].set_ylabel('D [bpm-scale]')
        axes[1].set_xlabel('recovery time [s]')
        for ax in axes:
            ax.legend()
            ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig('ode_solver_test.png', dpi=160)
        plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot', action='store_true')
    main(parser.parse_args().plot)
