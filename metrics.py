import numpy as np


def calculate_metrics(
    target,
    prediction,
    time,
    initial_hr=None
):
    target = np.asarray(target).reshape(-1)
    prediction = np.asarray(prediction).reshape(-1)
    time = np.asarray(time).reshape(-1)

    if not (
        len(target) == len(prediction) == len(time)
    ):
        raise ValueError("sequence lengths must match")

    error = prediction - target

    metrics = {
        "mae": np.mean(np.abs(error)),
        "rmse": np.sqrt(np.mean(error ** 2)),
        "bias": np.mean(error),
        "max_error": np.max(np.abs(error))
    }

    # calculate coefficient of determination
    ss_res = np.sum(error ** 2)
    ss_tot = np.sum(
        (target - np.mean(target)) ** 2
    )

    metrics["r2"] = (
        1 - ss_res / ss_tot
        if ss_tot > 0 else np.nan
    )

    # calculate heart rate recovery
    for seconds in [30, 60, 120, 180]:

        if time[0] <= seconds <= time[-1]:

            target_hr = np.interp(
                seconds, time, target
            )

            predicted_hr = np.interp(
                seconds, time, prediction
            )

            if initial_hr is not None:

                true_hrr = initial_hr - target_hr
                pred_hrr = initial_hr - predicted_hr

                metrics[f"hrr{seconds}_true"] = true_hrr
                metrics[f"hrr{seconds}_pred"] = pred_hrr
                metrics[f"hrr{seconds}_error"] = abs(
                    true_hrr - pred_hrr
                )

    return metrics