"""SSO encoder: static subject features and observed current-test history."""
import torch
from torch import nn
from .modules_cnn import CNNEncoder
from .modules_dense_nn import DenseNN


class Encoder(nn.Module):
    def __init__(self, static_input_dim=4, dynamic_input_dim=2,
                 static_embedding_dim=8, dynamic_embedding_dim=8,
                 cnn_channels=(16, 16, 32, 32, 32, 32), kernel_size=6):
        super().__init__()
        if kernel_size < 2 or not cnn_channels:
            raise ValueError('Apple CNN requires kernel_size >= 2 and at least one block')
        self.static_input_dim = static_input_dim
        self.dynamic_input_dim = dynamic_input_dim
        self.static_encoder = DenseNN(static_input_dim, 32, 16, static_embedding_dim)
        self.dynamic_encoder = CNNEncoder(dynamic_input_dim, *cnn_channels,
                                          dim_output_embedding=dynamic_embedding_dim,
                                          kernel_size=kernel_size)
        self.dim_embedding = static_embedding_dim + dynamic_embedding_dim

    def forward(self, subject_info, history, history_lengths):
        """subject_info: (B,4); history: (B,L,2); lengths: (B,).

        History contains only observed, normalized HR and binary activity,
        sampled at 1 Hz, right padded. Lengths count valid samples.
        """
        if subject_info.ndim != 2 or subject_info.shape[1] != self.static_input_dim:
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
        z_static = self.static_encoder(subject_info)
        z_dynamic = self.dynamic_encoder(history, lengths)
        return torch.cat((z_static, z_dynamic), dim=-1)
