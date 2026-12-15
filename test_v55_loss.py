"""standalone synthetic checks; run from the project root with python."""
import math
import torch
from ode import config
from ode.loss import (COMPONENT_KEYS, dynamics_loss, multiscale_dynamics_loss,
                      hrr_anchor_loss, recovery_loss)


def main():
    torch.set_num_threads(1)
    times = torch.arange(131, dtype=torch.float32)
    observed = torch.zeros((3, len(times)), dtype=torch.bool)
    observed[0, [0, 10, 20, 30, 58, 62, 120]] = True
    observed[1, [0, 12, 22, 32, 64]] = True
    observed[2, [0, 1]] = True  # no valid multiscale or hrr anchors
    target = torch.full(observed.shape, float('nan'))
    target[observed] = 150.0
    pred = torch.full(observed.shape, float('nan'))
    pred[observed] = 150.0 + (times / 10).expand_as(observed)[observed]
    pred.requires_grad_()

    # linear residual slope: exactly one bpm per reference 10 seconds
    multi, per_scale, counts = multiscale_dynamics_loss(pred, target, observed, times, return_details=True)
    assert torch.equal(counts[0], torch.tensor([3, 2, 3]))  # pairs include 30 -> 58 (28 s)
    assert torch.equal(counts[1], torch.tensor([3, 2, 2]))  # pairs include 32 -> 64 (32 s)
    assert (counts[2] == 0).all()
    assert torch.allclose(per_scale[:2], torch.full_like(per_scale[:2], 0.5), atol=1e-5)
    assert math.isclose(multi.item(), 1/3, abs_tol=1e-5)

    # nearest observed target; earlier point wins an exact tie
    hrr, losses, available, offsets = hrr_anchor_loss(pred, target, observed, times, return_details=True)
    assert available.tolist() == [[True, True], [True, False], [False, False]]
    assert offsets.tolist() == [[-2.0, 0.0], [4.0, 0.0], [0.0, 0.0]]
    assert math.isclose(hrr.item(), ((5.8**2+12**2)/2+6.4**2)/3, abs_tol=1e-4)

    # no eligible pairs or anchors is a finite differentiable zero
    assert multiscale_dynamics_loss(pred[2:], target[2:], observed[2:], times).item() == 0
    assert hrr_anchor_loss(pred[2:], target[2:], observed[2:], times).item() == 0

    # exact modes, no gradients through masked points, unchanged legacy diagnostic
    for ld, lh in ((0.5, 0), (0, 0.5), (0.5, 0.5), (0, 0)):
        loss, c = recovery_loss(pred, target, None, observed, lambda_z=0,
                                recovery_times=times, return_components=True,
                                lambda_dynamics=ld, lambda_hrr=lh)
        assert set(c) == set(COMPONENT_KEYS)
        expected = c['hr_mse'] + c['weighted_bias'] + ld * multi.detach() + lh * hrr.detach()
        assert torch.allclose(loss, expected)
        assert torch.allclose(c['dynamics_loss'], dynamics_loss(pred, target, observed, times))
        loss.backward()
        assert torch.isfinite(pred.grad).all()
        assert (pred.grad[~observed] == 0).all()
        assert pred.grad[:, 0].eq(0).all() if ld == 0 else True
        pred.grad = None

    # perfect predictions give zero for every optimized component
    exact = target.clone().requires_grad_()
    loss, c = recovery_loss(exact, target, None, observed, lambda_z=0, recovery_times=times,
                            return_components=True, lambda_dynamics=0.5, lambda_hrr=0.5)
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(exact.grad).all()
    print(f'PASS: {config.LOSS_EXPERIMENT} | observed masks, pair counts, time tolerance, '
          'hrr anchors, zero coverage, loss weights and gradients')


if __name__ == '__main__':
    main()
