"""sso encoder: static features and multiscale current-test history."""
import torch
from torch import nn
from .modules_cnn import CNNEncoder
from .modules_dense_nn import DenseNN
from .config import RECENT_POOLING_WINDOWS, FEATURE_EMBEDDING_DIM
from .effort_features import NAMES


class Encoder(nn.Module):
    def __init__(self, static_input_dim=4, dynamic_input_dim=2,
                 static_embedding_dim=8, dynamic_embedding_dim=8,
                 cnn_channels=(16, 16, 32, 32, 32, 32), kernel_size=6,
                 use_engineered_features=False, recent_windows=RECENT_POOLING_WINDOWS,
                 effort_dim=len(NAMES)):
        super().__init__()
        if kernel_size < 2 or not cnn_channels:
            raise ValueError('Apple CNN requires kernel_size >= 2 and at least one block')
        self.static_input_dim = static_input_dim
        self.dynamic_input_dim = dynamic_input_dim
        self.static_encoder = DenseNN(static_input_dim, 32, 16, static_embedding_dim)
        self.dynamic_encoder = CNNEncoder(
            dynamic_input_dim, *cnn_channels,
            dim_output_embedding=dynamic_embedding_dim, kernel_size=kernel_size,
            recent_windows=recent_windows)
        self.dim_embedding = static_embedding_dim + dynamic_embedding_dim

        self.feature_encoder = None
        self.info_dim = static_input_dim
        if use_engineered_features:
            self.feature_encoder = DenseNN(effort_dim, 32, 16, FEATURE_EMBEDDING_DIM)
            self.dim_embedding += FEATURE_EMBEDDING_DIM
            self.info_dim += effort_dim

    def forward(self, subject_info, history, history_lengths):
        # history: normalized hr and binary activity on the 1 hz context grid
        # lengths count valid grid samples, including interpolated context
        if subject_info.ndim != 2 or subject_info.shape[1] != self.info_dim:
            raise ValueError('Invalid subject_info shape')
        if history.ndim != 3 or history.shape[2] != self.dynamic_input_dim:
            raise ValueError('Invalid history shape')
        b, length, _ = history.shape
        if b == 0 or subject_info.shape[0] != b or length == 0:
            raise ValueError('Invalid batch or empty history')
        if subject_info.device != history.device or subject_info.dtype != history.dtype:
            raise ValueError('Inputs must have the same device and dtype')
        lengths = torch.as_tensor(history_lengths, device=history.device)
        if lengths.shape != (b,) or lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError('Lengths must be an integer vector of shape (B,)')
        lengths = lengths.long()
        if torch.any((lengths < 1) | (lengths > length)):
            raise ValueError('Lengths must be between 1 and L')
        mask = torch.arange(length, device=history.device)[None, :] < lengths[:, None]
        if not torch.isfinite(subject_info).all() or not torch.isfinite(history[mask]).all():
            raise ValueError('Valid inputs must be finite')
        history = history.masked_fill(~mask.unsqueeze(-1), 0)
        z_static = self.static_encoder(subject_info[:, :self.static_input_dim])
        z_dynamic = self.dynamic_encoder(history, lengths)
        parts = [z_static, z_dynamic]
        if self.feature_encoder is not None:
            parts.append(self.feature_encoder(subject_info[:, self.static_input_dim:]))
        return torch.cat(parts, dim=-1)
