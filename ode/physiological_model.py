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

        if x.shape != (
                self.recovery_demand.numel(), 2
        ):
            raise ValueError(
                "x must have shape (B, 2)"
            )

        hr = x[:, 0]
        demand = x[:, 1]

        p = self.params

        # restrict the evaluation of boundary functions
        hr_inside = torch.minimum(
            torch.maximum(hr, p["hr_min"]),
            p["hr_max"]
        )

        # lower heart rate boundary
        f_min = (
                        (
                                torch.abs(
                                    hr_inside - p["hr_min"] + EPSILON
                                ) + EPSILON
                        ) / 60.0
                ) ** p["alpha"]

        # upper heart rate boundary
        f_max = (
                        (
                                torch.abs(
                                    p["hr_max"] - hr_inside + EPSILON
                                ) + EPSILON
                        ) / 60.0
                ) ** p["beta"]

        # evaluate the interior derivative safely
        hr_dot_inside = (
                torch.exp(p["A"])
                * f_min
                * f_max
                * (demand - hr_inside)
                / 60.0
        )

        # select the appropriate physiological regime
        hr_dot = torch.where(
            hr >= p["hr_max"],
            p["hr_max"] - hr,
            torch.where(
                hr <= p["hr_min"],
                p["hr_min"] - hr,
                hr_dot_inside
            )
        )

        # physiological demand equation
        demand_dot = (
                             self.recovery_demand - demand
                     ) / 60.0 * torch.exp(p["B"])

        return torch.stack(
            (hr_dot, demand_dot),
            dim=-1
        )