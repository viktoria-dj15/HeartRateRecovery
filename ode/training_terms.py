"""Training-only corrections. Validation always uses the fixed loss."""
import torch
from . import config
from .loss import observed_residuals


class TimeWeights:
    def __init__(self, device):
        self.ends = torch.tensor(config.TIME_BIN_ENDS, device=device)
        self.weights = torch.ones(len(self.ends) + 1, device=device)
        self.begin()

    def begin(self):
        self.errors = torch.zeros_like(self.weights)
        self.counts = torch.zeros_like(self.weights)

    def correction(self, prediction, target, mask, times):
        residual, n = observed_residuals(prediction, target, mask)
        bins = torch.bucketize(times, self.ends)
        valid = mask.bool().clone()
        valid[:, 0] = False
        with torch.no_grad():
            self.errors.scatter_add_(0, bins, residual.detach().abs().sum(0).float())
            self.counts.scatter_add_(0, bins, valid.sum(0).float())
        # Replace only the trajectory MSE, preserving equal weight per recording.
        weights = self.weights[bins] * valid
        squared = residual.square()
        weighted = (squared * weights).sum(1) / weights.sum(1)
        return (weighted - squared.sum(1) / n).mean()

    @torch.no_grad()
    def finish(self):
        # Only previously observed training errors determine the next epoch.
        usable = self.counts >= 30
        mae = self.errors / self.counts.clamp_min(1)
        mean = self.errors.sum() / self.counts.sum().clamp_min(1)
        relative = (mae / mean.clamp_min(1e-6)).clamp(.75, 1.5)
        target = torch.where(usable & (mean > 0), relative, torch.ones_like(mae))
        self.weights.lerp_(target, .3)


def spread_penalty(params, hr0):
    """Soft floors on batch spread; no incentive to exceed the floors."""
    if hr0.numel() < 2:
        return hr0.new_zeros(())
    terms = [(params['d0'] - hr0, config.OFFSET_STD_FLOOR)]
    if 'tau_fast_s' in params:
        terms.extend((params[k].log(), config.LOG_TAU_STD_FLOOR)
                     for k in ('tau_fast_s', 'tau_slow_s'))
    else:
        # log(tau) = log(60) - B
        terms.append((params['B'], config.LOG_TAU_STD_FLOOR))
    return torch.stack([(1 - x.std(unbiased=False) / floor).relu().square()
                        for x, floor in terms]).mean()
