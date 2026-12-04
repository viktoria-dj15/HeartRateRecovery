import math

import torch

from ode.evaluation import recovery_metrics


def main():

    recovery_times = torch.tensor([
        0., 60., 120.
    ])

    target_hr = torch.tensor([
        [160., 130., 110.],
        [150., 125., 0.]
    ])

    predicted_hr = torch.tensor([
        [160., 135., 108.],
        [150., 120., 999.]
    ])

    recovery_mask = torch.tensor([
        [True, True, True],
        [True, True, False]
    ])

    metrics = recovery_metrics(
        predicted_hr,
        target_hr,
        recovery_times,
        recovery_mask
    )

    # test mae
    assert math.isclose(
        metrics["mae"], 4.0,
        rel_tol=1e-5
    )

    print("PASS: MAE")

    # test rmse
    assert math.isclose(
        metrics["rmse"],
        math.sqrt(18),
        rel_tol=1e-5
    )

    print("PASS: RMSE")

    # test hrr60
    assert math.isclose(
        metrics["hrr60_mae"], 5.0,
        rel_tol=1e-5
    )

    assert metrics["hrr60_n"] == 2

    print("PASS: HRR60")

    # test hrr120
    assert math.isclose(
        metrics["hrr120_mae"], 2.0,
        rel_tol=1e-5
    )

    assert metrics["hrr120_n"] == 1

    print("PASS: HRR120")

    # test padding and initial heart rate exclusion
    assert metrics["n_points"] == 3

    print("PASS: masking")

    print(metrics)

    print("PASS: evaluation metrics")


if __name__ == "__main__":
    main()