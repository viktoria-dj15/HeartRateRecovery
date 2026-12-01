import torch
from torch import nn

from .encoder import Encoder
from .decoder import Decoder
from .physiological_model import PhysiologicalModel
from .ode_solver import solve_ode


class ODEModel(nn.Module):

    def __init__(self, step_size=1.0):
        super().__init__()

        # initialize trainable modules
        self.encoder = Encoder()

        self.dim_embedding = (
            self.encoder.dim_embedding
        )

        self.decoder = Decoder(
            embedding_dim=self.dim_embedding
        )

        self.step_size = step_size

    def forward(
        self,
        subject_info,
        history,
        history_lengths,
        hr0,
        recovery_times
    ):

        # encode only the observed part
        # of the current test
        embedding = self.encoder(
            subject_info,
            history,
            history_lengths
        )

        # generate personalized
        # physiological parameters
        parameters = self.decoder(
            embedding
        )

        # validate initial heart rate
        batch_size = embedding.shape[0]

        if hr0.shape != (batch_size,):
            raise ValueError(
                "hr0 must have shape (B,)"
            )

        # keep initial conditions in bpm
        hr0 = hr0.to(
            device=embedding.device,
            dtype=embedding.dtype
        )

        # prepare the recovery time grid
        recovery_times = torch.as_tensor(
            recovery_times,
            device=hr0.device,
            dtype=hr0.dtype
        )

        if not torch.isfinite(hr0).all():
            raise ValueError(
                "hr0 must be finite"
            )

        if (
            recovery_times.ndim != 1
            or recovery_times.numel() < 2
            or not torch.isfinite(
                recovery_times
            ).all()
            or recovery_times[0] != 0
            or not torch.all(
                recovery_times[1:]
                > recovery_times[:-1]
            )
        ):
            raise ValueError(
                "recovery_times must be "
                "increasing and start at zero"
            )

        # initialize physiological system
        physiological_model = PhysiologicalModel(
            parameters
        )

        # solve the differential equations
        predicted_hr, predicted_d = solve_ode(
            physiological_model,
            hr0,
            parameters["d0"],
            recovery_times,
            step_size=self.step_size
        )

        # return predictions without
        # breaking the computation graph
        return {
            "predicted_hr": predicted_hr,
            "predicted_d": predicted_d,
            "embedding": embedding,
            "parameters": parameters
        }