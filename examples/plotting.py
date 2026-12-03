from pathlib import Path
#used for trainer test
import matplotlib.pyplot as plt
import torch


def finish_plot(fig, save_path=None, show=True):

    # save figure if a path is provided
    fig.tight_layout()

    if save_path is not None:

        save_path = Path(save_path)

        save_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(save_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_loss(history, save_path=None, show=True):

    epochs = range(
        1, len(history["train_loss"]) + 1
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        epochs,
        history["train_loss"],
        label="training loss"
    )

    ax.plot(
        epochs,
        history["val_loss"],
        label="validation loss"
    )

    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("training and validation loss")

    ax.legend()
    ax.grid(alpha=0.3)

    finish_plot(fig, save_path, show)


def plot_recovery(
    output,
    batch,
    sample_idx=0,
    save_path=None,
    show=True
):

    # extract prediction and target
    predicted_hr = output["predicted_hr"][
        sample_idx
    ].detach().cpu()

    target_hr = batch["target_hr"][
        sample_idx
    ].detach().cpu()

    times = batch["recovery_times"].detach().cpu()

    mask = batch["recovery_mask"][
        sample_idx
    ].detach().cpu().bool()

    # ignore invalid recovery samples
    predicted_hr = predicted_hr.masked_fill(
        ~mask, float("nan")
    )

    target_hr = target_hr.masked_fill(
        ~mask, float("nan")
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        times,
        target_hr,
        label="target heart rate"
    )

    ax.plot(
        times,
        predicted_hr,
        linestyle="--",
        label="predicted heart rate"
    )

    ax.set_xlabel("recovery time [s]")
    ax.set_ylabel("heart rate [bpm]")
    ax.set_title("heart rate recovery")

    ax.legend()
    ax.grid(alpha=0.3)

    finish_plot(fig, save_path, show)


def plot_demand(
    output,
    batch,
    sample_idx=0,
    save_path=None,
    show=True
):

    # extract latent physiological demand
    demand = output["predicted_d"][
        sample_idx
    ].detach().cpu()

    times = batch["recovery_times"].detach().cpu()

    mask = batch["recovery_mask"][
        sample_idx
    ].detach().cpu().bool()

    demand = demand.masked_fill(
        ~mask, float("nan")
    )

    recovery_demand = output["parameters"][
        "recovery_demand"
    ][sample_idx].detach().cpu().item()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        times,
        demand,
        label="latent demand"
    )

    ax.axhline(
        recovery_demand,
        linestyle="--",
        label="target recovery demand"
    )

    ax.set_xlabel("recovery time [s]")
    ax.set_ylabel("physiological demand [bpm]")
    ax.set_title("latent physiological demand")

    ax.legend()
    ax.grid(alpha=0.3)

    finish_plot(fig, save_path, show)