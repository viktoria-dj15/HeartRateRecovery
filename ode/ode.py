import torch
from . import config
from torch import nn
from .config import LAMBDA_EMBEDDING
from .encoder import Encoder
from .effort_features import NAMES
from .decoder import Decoder
from .physiological_model import PhysiologicalModel
from .ode_solver import solve_ode


class ODEModel(nn.Module):

    @classmethod
    def from_saved_weights(cls, state, normalizer):
        # Restore the training architecture independently of the current switch.
        enabled = any(k.startswith('encoder.feature_encoder.') for k in state)
        if enabled != ('effort' in normalizer):
            raise ValueError('Use the normalizer saved with this checkpoint')
        width = state['encoder.dynamic_encoder.linear.weight'].shape[1]
        windows = () if width == config.CNN_CHANNELS[-1] else config.RECENT_POOLING_WINDOWS
        bi = 'decoder.ode_parameter_functions.fast_weight.'
        model = cls(use_engineered_features=enabled, recent_windows=windows,
                    biexponential=any(k.startswith(bi) for k in state),
                    effort_dim=len(normalizer['effort'].get('names', NAMES)) if enabled else len(NAMES))
        model.load_state_dict(state, strict=True)
        return model

    def __init__(self, step_size=config.ODE_STEP_SIZE, use_engineered_features=False,
                 recent_windows=config.RECENT_POOLING_WINDOWS, biexponential=False,
                 effort_dim=len(NAMES)):
        super().__init__()

        # initialize encoder
        self.encoder = Encoder(
            static_input_dim=config.STATIC_INPUT_DIM,
            dynamic_input_dim=config.DYNAMIC_INPUT_DIM,
            static_embedding_dim=config.STATIC_EMBEDDING_DIM,
            dynamic_embedding_dim=config.DYNAMIC_EMBEDDING_DIM,
            cnn_channels=config.CNN_CHANNELS,
            kernel_size=config.KERNEL_SIZE,
            use_engineered_features=use_engineered_features,
            recent_windows=recent_windows, effort_dim=effort_dim
        )

        self.dim_embedding = self.encoder.dim_embedding

        # initialize decoder
        self.decoder = Decoder(
            dim_embedding=self.dim_embedding, biexponential=biexponential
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

        # encode input data
        embedding = self.encoder(
            subject_info,
            history,
            history_lengths
        )

        # validate initial heart rate
        batch_size = embedding.shape[0]

        if hr0.shape != (batch_size,):
            raise ValueError("hr0 must have shape (B,)")

        hr0 = hr0.to(
            device=embedding.device,
            dtype=embedding.dtype
        )

        if not torch.isfinite(hr0).all():
            raise ValueError("hr0 must be finite")

        # decode physiological parameters
        params, d0, recovery_demand = self.decoder(
            embedding,
            hr0
        )

        # prepare recovery time grid
        recovery_times = torch.as_tensor(
            recovery_times,
            device=hr0.device,
            dtype=hr0.dtype
        )

        if (
            recovery_times.ndim != 1
            or recovery_times.numel() < 2
            or not torch.isfinite(recovery_times).all()
            or recovery_times[0] != 0
            or not torch.all(
                recovery_times[1:] > recovery_times[:-1]
            )
        ):
            raise ValueError(
                "recovery_times must be increasing "
                "and start at zero"
            )

        # initialize physiological model
        physiological_model = PhysiologicalModel(
            params,
            recovery_demand
        )

        # solve differential equations
        predicted_hr, predicted_d = solve_ode(
            physiological_model,
            hr0,
            d0,
            recovery_times,
            step_size=self.step_size
        )

        # collect all decoded parameters
        parameters = {
            **params,
            "d0": d0,
            "recovery_demand": recovery_demand
        }

        # return model outputs
        return {
            "predicted_hr": predicted_hr,
            "predicted_d": predicted_d,
            "embedding": embedding,
            "parameters": parameters
        }