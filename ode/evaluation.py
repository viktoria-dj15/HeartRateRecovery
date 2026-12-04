import math

import torch


def recovery_metrics(
    predicted_hr,
    target_hr,
    recovery_times,
    recovery_mask
):

    mask = recovery_mask.bool().clone()

    # exclude the initial heart rate from trajectory metrics
    mask[:, 0] = False

    if not mask.any():
        raise ValueError("no valid recovery samples")

    errors = (
        predicted_hr[mask] - target_hr[mask]
    )

    if not torch.isfinite(errors).all():
        raise ValueError("non-finite recovery errors")

    metrics = {
        "mae": errors.abs().mean().item(),
        "rmse": errors.square().mean().sqrt().item(),
        "n_points": errors.numel()
    }

    # calculate heart rate recovery errors
    for seconds in (60, 120):

        key = f"hrr{seconds}"

        time_idx = torch.where(
            torch.isclose(
                recovery_times,
                recovery_times.new_tensor(seconds)
            )
        )[0]

        metrics[f"{key}_mae"] = float("nan")
        metrics[f"{key}_n"] = 0

        if time_idx.numel() == 0:
            continue

        idx = time_idx[0].item()

        valid = (
            recovery_mask[:, 0].bool()
            & recovery_mask[:, idx].bool()
        )

        if not valid.any():
            continue

        predicted_hrr = (
            predicted_hr[valid, 0]
            - predicted_hr[valid, idx]
        )

        target_hrr = (
            target_hr[valid, 0]
            - target_hr[valid, idx]
        )

        hrr_errors = (
            predicted_hrr - target_hrr
        ).abs()

        metrics[f"{key}_mae"] = (
            hrr_errors.mean().item()
        )

        metrics[f"{key}_n"] = (
            hrr_errors.numel()
        )

    return metrics


@torch.no_grad()
def evaluate_model(model, loader, device=None):

    if device is None:
        device = next(model.parameters()).device

    model.eval()

    absolute_error = 0.0
    squared_error = 0.0
    n_points = 0

    hrr_errors = {60: 0.0, 120: 0.0}
    hrr_counts = {60: 0, 120: 0}

    for batch in loader:

        batch = {
            key: value.to(device)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in batch.items()
        }

        # generate predictions
        output = model(
            batch["subject_info"],
            batch["history"],
            batch["history_lengths"],
            batch["hr0"],
            batch["recovery_times"]
        )

        metrics = recovery_metrics(
            output["predicted_hr"],
            batch["target_hr"],
            batch["recovery_times"],
            batch["recovery_mask"]
        )

        count = metrics["n_points"]

        absolute_error += metrics["mae"] * count
        squared_error += metrics["rmse"] ** 2 * count

        n_points += count

        for seconds in (60, 120):

            key = f"hrr{seconds}"
            count = metrics[f"{key}_n"]

            if count > 0:

                hrr_errors[seconds] += (
                    metrics[f"{key}_mae"] * count
                )

                hrr_counts[seconds] += count

    if n_points == 0:
        raise ValueError("empty evaluation dataset")

    results = {
        "mae": absolute_error / n_points,
        "rmse": math.sqrt(
            squared_error / n_points
        ),
        "n_points": n_points
    }

    for seconds in (60, 120):

        count = hrr_counts[seconds]

        results[f"hrr{seconds}_mae"] = (
            hrr_errors[seconds] / count
            if count > 0 else float("nan")
        )

        results[f"hrr{seconds}_n"] = count

    return results