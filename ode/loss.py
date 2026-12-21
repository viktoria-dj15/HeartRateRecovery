import math

import torch
import torch.nn.functional as F

from ode.config import (LAMBDA_EMBEDDING, LAMBDA_BIAS, LAMBDA_DYNAMICS,
                        DYNAMICS_HUBER_DELTA, LAMBDA_HRR, DYNAMICS_SCALES,
                        DYNAMICS_TOLERANCE, DYNAMICS_REFERENCE_INTERVAL,
                        HRR_TIMES, HRR_TOLERANCE, EARLY_TIMES, EARLY_TOLERANCE,
                        LAMBDA_EARLY)


def observed_residuals(predicted_hr, target_hr, recovery_mask):

    # validate input dimensions
    if predicted_hr.ndim != 2 or predicted_hr.shape != target_hr.shape:
        raise ValueError('predicted_hr and target_hr must have the same (B, T) shape')
    if recovery_mask.shape != predicted_hr.shape:
        raise ValueError('recovery_mask must have shape (B, T)')
    if predicted_hr.shape[0] == 0 or predicted_hr.shape[1] < 2:
        raise ValueError('at least one test and one future sample are required')

    # exclude the supplied initial condition and non-observed targets
    valid = recovery_mask.to(device=predicted_hr.device, dtype=torch.bool).clone()
    valid[:, 0] = False
    counts = valid.sum(dim=1)
    if torch.any(counts == 0):
        raise ValueError('each test must contain at least one valid future sample')

    target_hr = target_hr.to(device=predicted_hr.device, dtype=predicted_hr.dtype)
    if not torch.isfinite(predicted_hr[valid]).all() or not torch.isfinite(target_hr[valid]).all():
        raise ValueError('valid heart rate values must be finite')

    # mask before subtraction and give each recording equal weight
    pred = predicted_hr.masked_fill(~valid, 0.0)
    target = target_hr.masked_fill(~valid, 0.0)
    return pred - target, counts


def masked_mse(predicted_hr, target_hr, recovery_mask):
    residual, counts = observed_residuals(predicted_hr, target_hr, recovery_mask)
    return (residual.square().sum(dim=1) / counts).mean()


def bias_loss(predicted_hr, target_hr, recovery_mask):
    residual, counts = observed_residuals(predicted_hr, target_hr, recovery_mask)
    return (residual.sum(dim=1) / counts).square().mean()


def dynamics_loss(predicted_hr, target_hr, recovery_mask,
                  recovery_times=None, reference_interval=10.0, huber_delta=None):

    # compare consecutive observed endpoints using their elapsed time
    if predicted_hr.ndim != 2 or target_hr.shape != predicted_hr.shape:
        raise ValueError('predicted_hr and target_hr must have the same (B, T) shape')
    if recovery_mask.shape != predicted_hr.shape:
        raise ValueError('recovery_mask must have shape (B, T)')
    if not math.isfinite(reference_interval) or reference_interval <= 0:
        raise ValueError('reference_interval must be finite and positive')

    if huber_delta is not None and (not math.isfinite(huber_delta) or huber_delta <= 0):
        raise ValueError('huber_delta must be finite and positive')

    _, n_times = predicted_hr.shape
    if recovery_times is None:
        # backwards-compatible default for the existing 1 hz grid
        times = torch.arange(n_times, device=predicted_hr.device, dtype=predicted_hr.dtype)
    else:
        times = recovery_times.to(device=predicted_hr.device, dtype=predicted_hr.dtype)
    if times.ndim != 1 or times.numel() != n_times:
        raise ValueError('recovery_times must be a shared (T,) grid')
    if not torch.isfinite(times).all() or not (times[1:] > times[:-1]).all():
        raise ValueError('recovery_times must be finite and strictly increasing')

    valid = recovery_mask.to(device=predicted_hr.device, dtype=torch.bool)
    target = target_hr.to(device=predicted_hr.device, dtype=predicted_hr.dtype)
    if not torch.isfinite(predicted_hr[valid]).all() or not torch.isfinite(target[valid]).all():
        raise ValueError('observed heart rate values must be finite')

    # find the preceding observed index for every time step, without using padding
    indices = torch.arange(n_times, device=predicted_hr.device).expand_as(valid)
    latest = torch.where(valid, indices, -1).cummax(dim=1).values
    previous = torch.cat((torch.full_like(latest[:, :1], -1), latest[:, :-1]), dim=1)
    pairs = valid & (previous >= 0)
    previous = previous.clamp_min(0)

    # compute differences of residuals at adjacent observed endpoints
    residual = predicted_hr.masked_fill(~valid, 0.0) - target.masked_fill(~valid, 0.0)
    previous_residual = residual.gather(1, previous)
    elapsed = times.unsqueeze(0) - times[previous]
    elapsed = torch.where(pairs, elapsed, torch.ones_like(elapsed))
    scaled_error = (residual - previous_residual) * (reference_interval / elapsed)
    # preserve the squared diagnostic and optionally use a robust penalty
    if huber_delta is None:
        pair_error = scaled_error.square()
    else:
        pair_error = F.huber_loss(
            scaled_error, torch.zeros_like(scaled_error),
            reduction='none', delta=huber_delta
        )
    pair_error = pair_error.masked_fill(~pairs, 0.0)

    # normalize by pair count, then average over recordings with pairs
    counts = pairs.sum(dim=1)
    has_pairs = counts > 0
    if not has_pairs.any():
        return predicted_hr.new_zeros(())
    return (pair_error.sum(dim=1)[has_pairs] / counts[has_pairs]).mean()


def embedding_regularization(embedding):
    if embedding.ndim != 2 or embedding.numel() == 0:
        raise ValueError('embedding must be a nonempty (B, embedding_dim) tensor')
    if not torch.isfinite(embedding).all():
        raise ValueError('embedding must be finite')
    return embedding.square().mean()


def _shared_times(predicted_hr, recovery_times):
    # use the actual shared time grid in seconds
    n_times = predicted_hr.shape[1]
    if recovery_times is None:
        times = torch.arange(n_times, device=predicted_hr.device,
                             dtype=predicted_hr.dtype)
    else:
        times = recovery_times.to(device=predicted_hr.device,
                                  dtype=predicted_hr.dtype)
    if times.ndim != 1 or times.numel() != n_times:
        raise ValueError('recovery_times must be a shared (T,) grid')
    if not torch.isfinite(times).all() or not (times[1:] > times[:-1]).all():
        raise ValueError('recovery_times must be finite and strictly increasing')
    if not torch.isclose(times[0], times.new_zeros(())):
        raise ValueError('recovery_times must start at zero')
    return times


def _valid_residual(predicted_hr, target_hr, recovery_mask):
    # keep t=0 only if the onset is an observed measurement
    if predicted_hr.ndim != 2 or target_hr.shape != predicted_hr.shape:
        raise ValueError('predicted_hr and target_hr must have the same (B, T) shape')
    if recovery_mask.shape != predicted_hr.shape:
        raise ValueError('recovery_mask must have shape (B, T)')
    if predicted_hr.shape[0] == 0 or predicted_hr.shape[1] < 2:
        raise ValueError('empty batch or recovery grid too short')
    valid = recovery_mask.to(device=predicted_hr.device, dtype=torch.bool)
    target = target_hr.to(device=predicted_hr.device, dtype=predicted_hr.dtype)
    if not torch.isfinite(predicted_hr[valid]).all() or not torch.isfinite(target[valid]).all():
        raise ValueError('observed heart rate values must be finite')
    residual = predicted_hr.masked_fill(~valid, 0.0) - target.masked_fill(~valid, 0.0)
    return residual, valid


def multiscale_dynamics_loss(predicted_hr, target_hr, recovery_mask,
                             recovery_times=None, scales=DYNAMICS_SCALES,
                             tolerance=DYNAMICS_TOLERANCE,
                             reference_interval=DYNAMICS_REFERENCE_INTERVAL,
                             huber_delta=DYNAMICS_HUBER_DELTA,
                             return_details=False):
    """compare all observed pairs in a time band, then average within each recording."""
    if not scales or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('invalid dynamics scales or tolerance')
    if any(not math.isfinite(s) or s <= tolerance for s in scales):
        raise ValueError('each scale must exceed the nonnegative tolerance')
    if not math.isfinite(reference_interval) or reference_interval <= 0:
        raise ValueError('invalid reference interval')
    if not math.isfinite(huber_delta) or huber_delta <= 0:
        raise ValueError('invalid huber delta')
    residual, valid = _valid_residual(predicted_hr, target_hr, recovery_mask)
    times = _shared_times(predicted_hr, recovery_times)
    # identify candidate index pairs on the shared grid, not separately for each recording
    elapsed = times[None, :] - times[:, None]
    losses, counts = [], []
    for scale in scales:
        i, j = torch.where((elapsed >= scale - tolerance) &
                           (elapsed <= scale + tolerance))
        # a pair is eligible only when both endpoints are retained observations
        pairs = valid[:, i] & valid[:, j]
        n_pairs = pairs.sum(dim=1)
        error = (residual[:, j] - residual[:, i]) * (reference_interval / elapsed[i, j])
        penalty = F.huber_loss(error, torch.zeros_like(error), reduction='none',
                               delta=huber_delta).masked_fill(~pairs, 0.0)
        losses.append(penalty.sum(dim=1) / n_pairs.clamp_min(1))
        counts.append(n_pairs)
    scale_losses = torch.stack(losses, dim=1)
    pair_counts = torch.stack(counts, dim=1)
    available = pair_counts > 0
    # equal weight for each available scale, then equal weight for each recording
    # recordings without any eligible pair contribute zero to this auxiliary term
    per_recording = scale_losses.sum(dim=1) / available.sum(dim=1).clamp_min(1)
    loss = per_recording.mean()
    if return_details:
        return loss, scale_losses, pair_counts
    return loss


def hrr_anchor_loss(predicted_hr, target_hr, recovery_mask,
                    recovery_times=None, anchors=HRR_TIMES,
                    tolerance=HRR_TOLERANCE, return_details=False):
    """square HR error at the closest retained observation to each HRR horizon."""
    if not anchors or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('invalid hrr anchors or tolerance')
    if any(not math.isfinite(a) or a <= tolerance for a in anchors):
        raise ValueError('each anchor must exceed the nonnegative tolerance')
    residual, valid = _valid_residual(predicted_hr, target_hr, recovery_mask)
    times = _shared_times(predicted_hr, recovery_times)
    losses, available, offsets = [], [], []
    for anchor in anchors:
        distance = (times - anchor).abs().expand_as(valid)
        eligible = valid & (distance <= tolerance) & (times[None, :] > 0)
        # argmin selects the earlier observation in an exact tie
        idx = distance.masked_fill(~eligible, float('inf')).argmin(dim=1)
        has_anchor = eligible.any(dim=1)
        error = residual.gather(1, idx[:, None]).squeeze(1)
        losses.append(error.square().masked_fill(~has_anchor, 0.0))
        available.append(has_anchor)
        offsets.append((times[idx] - anchor).masked_fill(~has_anchor, 0.0))
    anchor_losses = torch.stack(losses, dim=1)
    available = torch.stack(available, dim=1)
    offsets = torch.stack(offsets, dim=1)
    # do not make a missing horizon a fabricated target
    per_recording = anchor_losses.sum(dim=1) / available.sum(dim=1).clamp_min(1)
    loss = per_recording.mean()
    if return_details:
        return loss, anchor_losses, available, offsets
    return loss


def early_recovery_loss(predicted_hr, target_hr, recovery_mask,
                        recovery_times=None, return_details=False):
    """Compare changes from observed onset at the nearest measured early times."""
    residual, valid = _valid_residual(predicted_hr, target_hr, recovery_mask)
    # Error in HR change is the difference between current and initial errors.
    change_error = residual - residual[:, :1]
    eligible = valid & valid[:, :1]
    return hrr_anchor_loss(change_error, torch.zeros_like(change_error), eligible,
                           recovery_times, anchors=EARLY_TIMES,
                           tolerance=EARLY_TOLERANCE, return_details=return_details)


COMPONENT_KEYS = ('early_loss', 'weighted_early', 'early_coverage', 'hr_mse', 'bias_loss', 'dynamics_loss', 'weighted_bias',
                  'weighted_dynamics', 'weighted_embedding', 'mean_absolute_observed_bias',
                  'dynamics_huber_loss', 'multiscale_dynamics_loss', 'hrr_loss',
                  'weighted_hrr', 'multiscale_coverage', 'hrr_coverage') + tuple(
    key for scale in DYNAMICS_SCALES for key in
    (f'dynamics_{scale}s', f'dynamics_{scale}s_pairs', f'dynamics_{scale}s_coverage')
) + tuple(key for anchor in HRR_TIMES for key in
          (f'hrr_{anchor}s_mse', f'hrr_{anchor}s_coverage'))


def recovery_loss(predicted_hr, target_hr, embedding, recovery_mask,
                  lambda_z=LAMBDA_EMBEDDING, recovery_times=None,
                  return_components=False, lambda_bias=LAMBDA_BIAS,
                  lambda_dynamics=LAMBDA_DYNAMICS,
                  dynamics_huber_delta=DYNAMICS_HUBER_DELTA,
                  lambda_hrr=LAMBDA_HRR, lambda_early=LAMBDA_EARLY):
    for name, value in (('lambda_z', lambda_z), ('lambda_bias', lambda_bias),
                        ('lambda_dynamics', lambda_dynamics), ('lambda_hrr', lambda_hrr),
                        ('lambda_early', lambda_early)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')

    # unchanged observed mse and per-recording bias loss
    residual, counts = observed_residuals(predicted_hr, target_hr, recovery_mask)
    per_recording_bias = residual.sum(dim=1) / counts
    hr_loss = (residual.square().sum(dim=1) / counts).mean()
    b_loss = per_recording_bias.square().mean()

    # keep legacy consecutive-point metrics for comparison, not optimization
    with torch.no_grad():
        delta_loss = dynamics_loss(predicted_hr, target_hr, recovery_mask,
                                   recovery_times=recovery_times)
        robust_delta_loss = dynamics_loss(predicted_hr, target_hr, recovery_mask,
                                          recovery_times=recovery_times,
                                          huber_delta=dynamics_huber_delta)

    # evaluate both new components in every experiment; disable unused gradients
    with torch.set_grad_enabled(torch.is_grad_enabled() and lambda_dynamics > 0):
        multi, scale_losses, pair_counts = multiscale_dynamics_loss(
            predicted_hr, target_hr, recovery_mask, recovery_times=recovery_times,
            huber_delta=dynamics_huber_delta, return_details=True)
    with torch.set_grad_enabled(torch.is_grad_enabled() and lambda_hrr > 0):
        hrr, anchor_losses, anchors_available, _ = hrr_anchor_loss(
            predicted_hr, target_hr, recovery_mask, recovery_times=recovery_times,
            return_details=True)

    with torch.set_grad_enabled(torch.is_grad_enabled() and lambda_early > 0):
        early, _, early_available, _ = early_recovery_loss(
            predicted_hr, target_hr, recovery_mask, recovery_times, return_details=True)

    if lambda_z == 0:
        z_loss = predicted_hr.new_zeros(())
    else:
        if embedding is None or embedding.ndim != 2 or embedding.shape[0] != predicted_hr.shape[0]:
            raise ValueError('embedding must have shape (B, embedding_dim)')
        z_loss = embedding_regularization(embedding)

    bias_term = lambda_bias * b_loss
    dynamics_term = lambda_dynamics * multi
    hrr_term = lambda_hrr * hrr
    embedding_term = lambda_z * z_loss
    loss = hr_loss + bias_term + dynamics_term + hrr_term + embedding_term
    if lambda_early > 0:
        loss = loss + lambda_early * early
    if return_components:
        components = {
            'early_loss': early.detach(),
            'weighted_early': lambda_early * early.detach(),
            'early_coverage': early_available.float().mean(),
            'hr_mse': hr_loss.detach(),
            'bias_loss': b_loss.detach(),
            'dynamics_loss': delta_loss.detach(),
            'dynamics_huber_loss': robust_delta_loss.detach(),
            'multiscale_dynamics_loss': multi.detach(),
            'hrr_loss': hrr.detach(),
            'weighted_bias': bias_term.detach(),
            'weighted_dynamics': dynamics_term.detach(),
            'weighted_hrr': hrr_term.detach(),
            'weighted_embedding': embedding_term.detach(),
            'mean_absolute_observed_bias': per_recording_bias.abs().mean().detach(),
            'multiscale_coverage': (pair_counts > 0).any(dim=1).float().mean(),
            'hrr_coverage': anchors_available.any(dim=1).float().mean(),
        }
        # use batch means with zeros for unavailable scales/anchors so epoch
        # aggregation remains exact; coverage makes the denominator explicit
        for k, scale in enumerate(DYNAMICS_SCALES):
            components[f'dynamics_{scale}s'] = scale_losses[:, k].detach().mean()
            components[f'dynamics_{scale}s_pairs'] = pair_counts[:, k].float().mean()
            components[f'dynamics_{scale}s_coverage'] = (pair_counts[:, k] > 0).float().mean()
        for k, anchor in enumerate(HRR_TIMES):
            components[f'hrr_{anchor}s_mse'] = anchor_losses[:, k].detach().mean()
            components[f'hrr_{anchor}s_coverage'] = anchors_available[:, k].float().mean()
        return loss, components
    return loss
