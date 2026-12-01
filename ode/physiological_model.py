import torch
from torch import nn

EPSILON = 1e-3


class PhysiologicalModel(nn.Module):

    def __init__(
        self,
        params,
        recovery_demand
    ):
        super().__init__()

        required = (
            "A",
            "B",
            "alpha",
            "beta",
            "hr_min",
            "hr_max"
        )

        # Validate recovery demand
        if (
            recovery_demand.ndim != 1
            or recovery_demand.numel() == 0
        ):
            raise ValueError(
                "recovery_demand must have shape (B,)"
            )

        # Validate physiological parameters
        for name in required:

            if name not in params:
                raise ValueError(
                    f"Missing ODE parameter: {name}"
                )

            p = params[name]

            if (
                p.shape != recovery_demand.shape
                or p.device != recovery_demand.device
                or p.dtype != recovery_demand.dtype
            ):
                raise ValueError(
                    f"Invalid shape, dtype or device: {name}"
                )

        self.params = {
            name: params[name]
            for name in required
        }

        self.recovery_demand = recovery_demand

    def forward(self, t, x):

        # Validate state dimensions
        if x.shape != (
            self.recovery_demand.numel(), 2
        ):
            raise ValueError(
                "x must have shape (B, 2)"
            )

        # Extract state variables
        hr = x[:, 0]
        demand = x[:, 1]

        p = self.params

        # Lower HR boundary function
        f_min = (
            (
                torch.abs(
                    hr - p["hr_min"] + EPSILON
                )
                + EPSILON
            ) / 60.0
        ) ** p["alpha"]

        # Upper HR boundary function
        f_max = (
            (
                torch.abs(
                    p["hr_max"] - hr + EPSILON
                )
                + EPSILON
            ) / 60.0
        ) ** p["beta"]

        # Heart rate differential equation
        hr_dot = torch.where(

            hr >= p["hr_max"],

            p["hr_max"] - hr,

            torch.where(

                hr <= p["hr_min"],

                p["hr_min"] - hr,

                torch.exp(p["A"])
                * f_min
                * f_max
                * (demand - hr)
                / 60.0
            )
        )

        # Physiological demand equation
        demand_dot = (
            self.recovery_demand - demand
        ) / 60.0 * torch.exp(p["B"])

        # Return both derivatives
        return torch.stack(
            (hr_dot, demand_dot),
            dim=-1
        )