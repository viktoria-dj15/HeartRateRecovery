#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2020 Apple Inc. All Rights Reserved.
#
# modified for sso: masked global and recent pooling
import torch
import torch.nn as nn


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x if self.chomp_size == 0 else x[:, :, :-self.chomp_size]


class SqueezeChannels(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.squeeze(2)


class CausalConvolutionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation,
                 batch_norm=False):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        layers = []
        conv1 = torch.nn.utils.weight_norm(nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=padding, dilation=dilation))
        layers.extend([conv1, Chomp1d(padding), nn.LeakyReLU()])
        if batch_norm:
            layers.append(nn.BatchNorm1d(out_channels))
        conv2 = torch.nn.utils.weight_norm(nn.Conv1d(
            out_channels, out_channels, kernel_size,
            padding=padding, dilation=dilation))
        layers.extend([conv2, Chomp1d(padding), nn.LeakyReLU()])
        if batch_norm:
            layers.append(nn.BatchNorm1d(out_channels))
        self.causal = nn.Sequential(*layers)
        self.upordownsample = (nn.Conv1d(in_channels, out_channels, 1)
                               if in_channels != out_channels else None)

    def forward(self, x):
        out_causal = self.causal(x)
        res = x if self.upordownsample is None else self.upordownsample(x)
        return out_causal + res


class CausalCNN(nn.Module):
    def __init__(self, *channels, kernel_size=3):
        super().__init__()
        layers = []
        dilation_size = 1
        for c_in, c_out in zip(channels, channels[1:]):
            layers.append(CausalConvolutionBlock(c_in, c_out, kernel_size,
                                                 dilation_size))
            dilation_size *= 2
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class CNNEncoder(nn.Module):
    """encode right-padded histories with shared causal features."""

    def __init__(self, *channels_cnn, dim_output_embedding=32, kernel_size=6,
                 recent_windows=(60, 30)):
        super().__init__()
        if len(channels_cnn) < 2 or kernel_size < 2:
            raise ValueError('at least one convolution block and kernel_size >= 2 required')
        self.recent_windows = tuple(recent_windows)
        if any(not isinstance(w, int) or w < 1 for w in self.recent_windows):
            raise ValueError('pooling windows must be positive integers')
        self.causal_cnn = CausalCNN(*channels_cnn, kernel_size=kernel_size)
        self.linear = nn.Linear(channels_cnn[-1] * (1 + len(self.recent_windows)),
                                dim_output_embedding)

    @staticmethod
    def masked_average(h, mask):
        # h: (b, c, l), mask: (b, l)
        counts = mask.sum(dim=1, keepdim=True)
        if (counts == 0).any():
            raise ValueError('empty pooling window')
        return h.masked_fill(~mask.unsqueeze(1), 0.0).sum(dim=2) / counts

    def forward(self, x, length=None):
        if x.ndim != 3 or x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError('x must be nonempty (b, l, c)')
        b, n_times, _ = x.shape
        if length is None:
            lengths = torch.full((b,), n_times, device=x.device, dtype=torch.long)
        else:
            lengths = torch.as_tensor(length, device=x.device)
            if lengths.shape != (b,) or lengths.dtype not in (torch.int32, torch.int64):
                raise ValueError('length must be an integer vector of shape (b,)')
            lengths = lengths.long()
        if ((lengths < 1) | (lengths > n_times)).any():
            raise ValueError('invalid history lengths')
        positions = torch.arange(n_times, device=x.device).unsqueeze(0)
        valid = positions < lengths.unsqueeze(1)
        x = x.masked_fill(~valid.unsqueeze(-1), 0.0)
        h = self.causal_cnn(x.transpose(1, 2))

        # average the entire history and its final windows independently
        pooled = [self.masked_average(h, valid)]
        for window in self.recent_windows:
            start = (lengths - window).clamp_min(0).unsqueeze(1)
            recent = valid & (positions >= start)
            pooled.append(self.masked_average(h, recent))
        return self.linear(torch.cat(pooled, dim=1))
