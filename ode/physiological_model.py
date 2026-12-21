import torch
from torch import nn

EPSILON = 1e-3


class PhysiologicalModel(nn.Module):

    def __init__(self, params, recovery_demand):
        super().__init__()

        self.biexponential = "fast_weight" in params
        required = ("A", "alpha", "beta", "hr_min", "hr_max")
        required += ("tau_fast_s", "tau_slow_s", "fast_weight") if self.biexponential else ("B",)

        # validate recovery demand
        if (recovery_demand.ndim != 1 or recovery_demand.numel() == 0):
            raise ValueError("recovery_demand must have shape (B,)")

        # validate physiological parameters
        for name in required:
            if name not in params:
                raise ValueError(f"Missing ODE parameter: {name}")

            p = params[name]

            if (
                p.shape != recovery_demand.shape
                or p.device != recovery_demand.device
                or p.dtype != recovery_demand.dtype
            ):
                raise ValueError(f"Invalid shape, dtype or device: {name}")

        # validate physiological boundaries
        if torch.any(params["hr_min"] >= params["hr_max"]):
            raise ValueError("hr_min must be lower than hr_max")

        if self.biexponential:
            fast, slow, w = (params[k] for k in ("tau_fast_s", "tau_slow_s", "fast_weight"))
            if not ((fast > 0) & (slow > fast) & torch.isfinite(slow) & (w >= 0) & (w <= 1)).all():
                raise ValueError("invalid time constants or mixture weight")

        self.params = {name: params[name] for name in required}

        self.recovery_demand = recovery_demand

    def demand(self, x):
        if not self.biexponential:
            return x[..., 1]
        return torch.lerp(x[..., 2], x[..., 1], self.params["fast_weight"])

    def forward(self, t, x):

        if x.shape != (self.recovery_demand.numel(), 3 if self.biexponential else 2):
            raise ValueError("invalid ODE state shape")

        hr = x[:, 0]
        demand = self.demand(x)

        p = self.params

        # restrict the evaluation of boundary functions
        hr_inside = torch.minimum(torch.maximum(hr, p["hr_min"]), p["hr_max"])

        # lower heart rate boundary
        f_min = ((torch.abs(hr_inside - p["hr_min"] + EPSILON) + EPSILON) / 60.0) ** p["alpha"]

        # upper heart rate boundary
        f_max = ((torch.abs(p["hr_max"] - hr_inside + EPSILON) + EPSILON) / 60.0) ** p["beta"]

        # evaluate the interior derivative safely
        hr_dot_inside = torch.exp(p["A"]) * f_min * f_max * (demand - hr_inside) / 60.0

        # allow heart rate to return to the interior
        hr_dot = torch.where(
            hr >= p["hr_max"],
            torch.minimum(
                p["hr_max"] - hr,
                (demand - hr) / 60.0
            ),
            torch.where(
                hr <= p["hr_min"],
                torch.maximum(
                    p["hr_min"] - hr,
                    (demand - hr) / 60.0
                ),
                hr_dot_inside
            )
        )

        # physiological demand equation
        if self.biexponential:
            fast_dot = (self.recovery_demand - x[:, 1]) / p["tau_fast_s"]
            slow_dot = (self.recovery_demand - x[:, 2]) / p["tau_slow_s"]
            return torch.stack((hr_dot, fast_dot, slow_dot), dim=-1)
        demand_dot = (self.recovery_demand - demand) / 60.0 * torch.exp(p["B"])

        return torch.stack((hr_dot, demand_dot), dim=-1)