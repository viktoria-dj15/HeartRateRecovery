from pathlib import Path
# used for trainer test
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

    # keep the original plot and save a separate component figure
    keys = [('hr_mse', 'observed mse [bpm²]'),
            ('bias_loss', 'bias loss [bpm²]'),
            ('mean_absolute_observed_bias', 'mean absolute bias [bpm]'),
            ('dynamics_loss', 'raw dynamics loss [bpm²]'),
            ('dynamics_huber_loss', 'huber dynamics loss [bpm²]'),
            ('weighted_dynamics', 'weighted dynamics loss [bpm²]'),
            ('multiscale_dynamics_loss', 'multiscale huber loss [bpm²]'),
            ('hrr_loss', 'hrr anchor mse [bpm²]'),
            ('weighted_hrr', 'weighted hrr loss [bpm²]')]
    available = [(k, label) for k, label in keys
                 if 'train_' + k in history and 'val_' + k in history]
    if available:
        fig, axes = plt.subplots(len(available), 1, figsize=(9, 3*len(available)),
                                 sharex=True, squeeze=False)
        for ax, (key, label) in zip(axes[:, 0], available):
            for split in ('train', 'val'):
                values = history[f'{split}_{key}']
                ax.plot(range(1, len(values)+1), values, label=split)
            ax.set_ylabel(label)
            ax.legend()
            ax.grid(alpha=0.3)
        axes[-1, 0].set_xlabel('epoch')
        component_path = None
        if save_path is not None:
            p = Path(save_path)
            component_path = p.with_name(p.stem + '_components' + p.suffix)
        finish_plot(fig, component_path, show)


def plot_recovery(
    output,
    batch,
    sample_idx=0,
    save_path=None,
    show=True
):

    # extract prediction and target
    predicted_hr = output["predicted_hr"][sample_idx].detach().cpu()
    target_hr = batch["target_hr"][sample_idx].detach().cpu()
    times = batch["recovery_times"].detach().cpu()
    mask = batch["recovery_mask"][sample_idx].detach().cpu().bool()

    # ignore invalid recovery samples
    predicted_hr = predicted_hr.masked_fill(~mask, float("nan"))
    target_hr = target_hr.masked_fill(~mask, float("nan"))

    fig, (ax, residual_ax) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )
    ax.plot(times, target_hr, label="target heart rate")
    ax.plot(times, predicted_hr, linestyle="--", label="predicted heart rate")

    # distinguish model initialization from the target at onset
    if mask[0]:
        ax.scatter(0, target_hr[0], marker="o", facecolors="none",
                   edgecolors="black", zorder=5, label="target at onset")
        ax.scatter(0, predicted_hr[0], marker="x", zorder=6,
                   label="model initial HR")
        if "hr0_raw" in batch:
            raw_hr0 = batch["hr0_raw"][sample_idx].detach().cpu()
            if torch.isfinite(raw_hr0):
                ax.scatter(0, raw_hr0, marker="+", zorder=7, label="raw onset HR")

    if "recovery_observed_mask" in batch:
        observed = batch["recovery_observed_mask"][sample_idx].detach().cpu().bool() & mask
        ax.scatter(times[observed], target_hr[observed], s=9, alpha=0.6,
                   label="retained HR observations")

    # report hrr using each curve's own starting value, as in the v4 analysis
    for seconds in (60, 120):
        hits = torch.nonzero(torch.isclose(times, times.new_tensor(float(seconds))) & mask).flatten()
        if len(hits) and mask[0]:
            j = int(hits[0])
            actual = float(target_hr[0] - target_hr[j])
            estimate = float(predicted_hr[0] - predicted_hr[j])
            ax.axvline(seconds, linestyle=":", alpha=0.5)
            ax.scatter(times[j], target_hr[j], s=20)
            ax.scatter(times[j], predicted_hr[j], s=20)
            ax.annotate(f"HRR{seconds}: {actual:.1f} / {estimate:.1f} bpm\nerror: {estimate-actual:+.1f}",
                        (seconds, 0.98), xycoords=("data", "axes fraction"),
                        xytext=(4, -4), textcoords="offset points", va="top", fontsize=8)
            residual_ax.axvline(seconds, linestyle=":", alpha=0.5)

    error = predicted_hr - target_hr
    residual_ax.plot(times, error)
    residual_ax.axhline(0, linestyle="--", color="gray", linewidth=1)
    residual_ax.set_ylabel("error [bpm]")
    residual_ax.set_xlabel("recovery time [s]")
    residual_ax.grid(alpha=0.3)
    ax.set_ylabel("heart rate [bpm]")
    title = "heart rate recovery"
    if "workout_id" in batch:
        title += f" | {batch['workout_id'][sample_idx]}"
    if "onset_review" in batch and bool(batch["onset_review"][sample_idx]):
        title += " | onset QC flag"
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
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
    demand = output["predicted_d"][sample_idx].detach().cpu()
    times = batch["recovery_times"].detach().cpu()
    mask = batch["recovery_mask"][sample_idx].detach().cpu().bool()
    demand = demand.masked_fill(~mask, float("nan"))

    recovery_demand = output["parameters"]["recovery_demand"][sample_idx].detach().cpu().item()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(times, demand, label="latent demand")
    ax.axhline(
        recovery_demand,
        linestyle="--",
        label="estimated steady-state recovery demand"
    )

    ax.set_xlabel("recovery time [s]")
    ax.set_ylabel("physiological demand [bpm]")
    ax.set_title("latent physiological demand")

    ax.legend()
    ax.grid(alpha=0.3)

    finish_plot(fig, save_path, show)
