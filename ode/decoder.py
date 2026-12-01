import torch
from torch import nn
from .modules_dense_nn import DenseNN, PersonalizedScalarNN


class Decoder(nn.Module):
    """decode a current-test embedding into recovery ode parameters."""

    def __init__(self, dim_embedding=16):
        super().__init__()
        self.dim_embedding = dim_embedding
        self.parameter_bounds = {
            'A': (-3.0, 5.0),
            'B': (-3.0, 5.0),
            'alpha': (0.1, 3.0),
            'beta': (0.1, 3.0),
            'hr_min': (40.0, 90.0),
            'hr_max': (140.0, 210.0),
        }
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
            dim_embedding, 32, 1, output_bounds=(50.0, 200.0)
        )
        # recovery is walking; no sprint-demand output is needed
        self.recovery_demand_fn = PersonalizedScalarNN(
            dim_embedding, 32, 16,
            personalization='none', output_bounds=(30.0, 250.0)
        )

    def forward(self, z):
        if z.ndim != 2 or z.shape[1] != self.dim_embedding:
            raise ValueError('z must have shape (batch_size, dim_embedding)')
        if z.shape[0] == 0 or not torch.isfinite(z).all():
            raise ValueError('z must be nonempty and finite')
        params = {
            name: network(z)
            for name, network in self.ode_parameter_functions.items()
        }
        d0 = self.initial_demand_fn(z).squeeze(-1)
        recovery_demand = self.recovery_demand_fn(z)
        return params, d0, recovery_demand
