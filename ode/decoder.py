
import torch
from torch import nn
from .modules_dense_nn import DenseNN, PersonalizedScalarNN


class Decoder(nn.Module):
    """decode a current-test embedding into recovery ode parameters."""

    def __init__(self, dim_embedding=16, biexponential=False):
        super().__init__()
        self.dim_embedding = dim_embedding
        self.parameter_bounds = {
            'A': (-3.0, 5.0),
            'B': (-3.0, 5.0),
            'alpha': (0.1, 3.0),
            'beta': (0.1, 3.0),
            'hr_min': (40.0, 90.0),
            'hr_max': (0.0, 1.0),
        }

        self.biexponential = biexponential
        if biexponential:
            # Seconds. A positive gap fixes the ordering of the two components.
            del self.parameter_bounds['B']
            self.parameter_bounds.update(tau_fast_s=(2., 90.), tau_gap_s=(1., 270.),
                                         fast_weight=(0., 1.))

        # reuse apple's bounded scalar networks
        self.ode_parameter_functions = nn.ModuleDict({
            name: PersonalizedScalarNN(
                dim_embedding, 32, 8,
                personalization='none',
                output_bounds=bounds,
            )
            for name, bounds in self.parameter_bounds.items()
        })

        # estimate only the unobserved initial demand
        self.initial_demand_fn = DenseNN(
            dim_embedding, 32, 1,
            output_bounds=(-30.0, 30.0)
        )

        # recovery is walking; no sprint-demand output is needed
        self.recovery_demand_fn = PersonalizedScalarNN(
            dim_embedding, 32, 16,
            personalization='none',
            output_bounds=(30.0, 250.0)
        )

    def forward(self, z, hr0):
        if z.ndim != 2 or z.shape[1] != self.dim_embedding:
            raise ValueError('z must have shape (batch_size, dim_embedding)')

        if z.shape[0] == 0 or not torch.isfinite(z).all():
            raise ValueError('z must be nonempty and finite')

        if hr0.shape != (z.shape[0],):
            raise ValueError('hr0 must have shape (batch_size,)')

        params = {
            name: network(z)
            for name, network in self.ode_parameter_functions.items()
        }

        # ensure that maximum heart rate exceeds initial heart rate
        if self.biexponential:
            params['tau_slow_s'] = params['tau_fast_s'] + params.pop('tau_gap_s')

        hr_max_lower = torch.maximum(
            hr0 + 10.0,
            torch.full_like(hr0, 140.0)
        )

        hr_max_upper = torch.maximum(
            hr_max_lower + 10.0,
            torch.full_like(hr0, 230.0)
        )

        params['hr_max'] = (
            hr_max_lower
            + params['hr_max'] * (hr_max_upper - hr_max_lower)
        )

        d0 = hr0 + self.initial_demand_fn(z).squeeze(-1)
        recovery_demand = self.recovery_demand_fn(z)

        return params, d0, recovery_demand
