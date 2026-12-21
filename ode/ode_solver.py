"""differentiable recovery integration using apple's rk4 approach."""
import math
import torch
from torchdiffeq import odeint


def solve_ode(physiological_model, hr0, d0, times, step_size=0.25):
    """return predicted hr and demand, both (batch_size, len(times)).

    times: shared elapsed recovery seconds, starting at zero.
    hr0 and d0: (batch_size,), in bpm-scale units, not standardized.
    """
    # validate initial states
    if hr0.ndim != 1 or hr0.numel() == 0 or d0.shape != hr0.shape:
        raise ValueError('hr0 and d0 must have shape (B,)')
    if (not hr0.is_floating_point() or d0.dtype != hr0.dtype
            or d0.device != hr0.device):
        raise ValueError('initial states must share floating dtype and device')
    if not torch.isfinite(hr0).all() or not torch.isfinite(d0).all():
        raise ValueError('initial states must be finite')
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError('step_size must be finite and positive')

    # use the same device and dtype as the initial state
    times = torch.as_tensor(times, dtype=hr0.dtype, device=hr0.device)
    if (times.ndim != 1 or times.numel() < 2
            or not torch.isfinite(times).all() or times[0] != 0
            or not (times[1:] > times[:-1]).all()):
        raise ValueError('times must be finite, increasing, and start at zero')

    # Both components start at the same decoded demand.
    bi = getattr(physiological_model, 'biexponential', False)
    x0 = torch.stack((hr0, d0, d0) if bi else (hr0, d0), dim=-1)

    # integrate the system without detaching the decoder outputs
    solution = odeint(physiological_model, x0, times, method='rk4',
                      options={'step_size': float(step_size)})
    if not torch.isfinite(solution).all():
        raise FloatingPointError('non-finite ode solution; check parameters and step size')

    # (T, B, states) -> two tensors (B, T), including t=0
    predicted_hr = solution[:, :, 0].transpose(0, 1)
    demand = physiological_model.demand(solution) if bi else solution[:, :, 1]
    predicted_d = demand.transpose(0, 1)
    return predicted_hr, predicted_d
