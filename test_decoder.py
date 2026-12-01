import torch
from ode.decoder import Decoder


def main():
    torch.manual_seed(0)
    decoder = Decoder()
    z = torch.randn(3, 16, requires_grad=True)
    params, d0, recovery_demand = decoder(z)
    outputs = {**params, 'd0': d0, 'recovery_demand': recovery_demand}
    bounds = {**decoder.parameter_bounds, 'd0': (50., 200.),
              'recovery_demand': (30., 250.)}
    for name, value in outputs.items():
        low, high = bounds[name]
        assert value.shape == (3,)
        assert torch.isfinite(value).all()
        assert ((value >= low) & (value <= high)).all()
        print(name, value.detach())
    assert (params['hr_min'] < params['hr_max']).all()
    # synthetic objective only: verify differentiability
    loss = sum((v / bounds[k][1]).square().mean() for k, v in outputs.items())
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in decoder.parameters())
    print('PASS: shapes, bounds and gradients')


if __name__ == '__main__':
    main()
