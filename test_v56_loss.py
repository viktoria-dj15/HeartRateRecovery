import torch
from ode import config
from ode.loss import early_recovery_loss, recovery_loss


def test_early():
    times = torch.tensor([0., 4., 5., 6., 10., 13., 15.])
    target = torch.tensor([[170., 168., 167., 166., 165., 164., 163.]])
    pred = (target + torch.tensor([[2., 5., 90., 9., -2., 10., 80.]])).requires_grad_()
    mask = torch.tensor([[True, True, False, True, True, True, False]])
    early, _, available, offsets = early_recovery_loss(pred, target, mask, times, True)
    assert available.tolist() == [[True, True, False]]
    assert offsets[0, 0] == -1
    assert early.item() == (3**2 + 4**2) / 2
    early.backward()
    assert pred.grad.tolist() == [[1., 3., 0., 0., -4., 0., 0.]]
    assert early_recovery_loss(target + 2, target, mask, times).item() == 0
    args = dict(lambda_z=0, recovery_times=times, lambda_hrr=.5, lambda_dynamics=.5)
    base = recovery_loss(pred, target, None, mask, lambda_early=0, **args)
    new, c = recovery_loss(pred, target, None, mask, lambda_early=.5,
                           return_components=True, **args)
    assert torch.allclose(new, base + .5 * early)
    assert c['weighted_early'].item() == 6.25
    if config.LOSS_EXPERIMENT == 'v5.6':
        assert torch.allclose(new, recovery_loss(pred, target, None, mask,
                                                recovery_times=times, lambda_z=0))
    mask[:, 0] = False
    assert early_recovery_loss(pred, target, mask, times).item() == 0


if __name__ == '__main__':
    test_early()
    print('PASS', config.LOSS_EXPERIMENT)
