import math
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from ode.ode import ODEModel
from ode.trainer import Trainer

from examples.plotting import (
    plot_loss,
    plot_recovery,
    plot_demand
)


def create_synthetic_batch(seed):

    generator = torch.Generator()
    generator.manual_seed(seed)

    # synthetic static data
    subject_info = torch.randn(
        3, 4,
        generator=generator
    )

    subject_info[:, 3] = torch.tensor(
        [0., 1., 0.]
    )

    # different history lengths
    history_lengths = torch.tensor([
        361, 420, 500
    ])

    sequences = []

    for n in history_lengths.tolist():

        hr = torch.linspace(-0.5, 1.5, n)

        hr += 0.05 * torch.randn(
            n, generator=generator
        )

        activity = torch.zeros(n)
        activity[n // 2:] = 1

        sequences.append(
            torch.stack(
                (hr, activity),
                dim=-1
            )
        )

    history = pad_sequence(
        sequences,
        batch_first=True
    )

    # initial heart rate
    hr0 = torch.tensor([
        160., 155., 165.
    ])

    hr0 += torch.randn(
        3, generator=generator
    )

    # recovery time grid
    recovery_times = torch.arange(
        61, dtype=torch.float32
    )

    # synthetic recovery targets
    target_hr = 85 + (
        hr0[:, None] - 85
    ) * torch.exp(-recovery_times / 60)

    # different recovery lengths
    recovery_mask = torch.ones_like(
        target_hr,
        dtype=torch.bool
    )

    recovery_mask[1, 51:] = False
    recovery_mask[2, 41:] = False

    return {
        "subject_info": subject_info,
        "history": history,
        "history_lengths": history_lengths,
        "hr0": hr0,
        "recovery_times": recovery_times,
        "target_hr": target_hr,
        "recovery_mask": recovery_mask
    }


def main():

    torch.manual_seed(0)
    torch.set_num_threads(1)

    # initialize model and trainer
    model = ODEModel()

    trainer = Trainer(
        model,
        device="cpu"
    )

    # separate synthetic training and validation batches
    train_batch = create_synthetic_batch(seed=10)
    val_batch = create_synthetic_batch(seed=20)

    train_loader = [train_batch]
    val_loader = [val_batch]

    # test 1: training updates model weights
    before = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
    }

    train_loss = trainer.train_epoch(
        train_loader
    )

    assert math.isfinite(train_loss)

    for prefix in ("encoder.", "decoder."):

        assert any(
            not torch.equal(
                before[name], p.detach()
            )
            for name, p in model.named_parameters()
            if name.startswith(prefix)
        )

    print("PASS: training epoch")
    print("PASS: parameter updates")

    # test 2: validation does not update weights
    before_validation = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
    }

    val_loss = trainer.validate_epoch(
        val_loader
    )

    assert math.isfinite(val_loss)

    assert all(
        torch.equal(
            before_validation[name],
            p.detach()
        )
        for name, p in model.named_parameters()
    )

    print("PASS: validation epoch")
    print("PASS: validation weight invariance")

    # test 3: complete training process
    results_dir = Path("results/synthetic_test")

    checkpoint_path = (
        results_dir / "best_model.pt"
    )

    history = trainer.fit(
        train_loader,
        val_loader,
        num_epochs=5,
        patience=3,
        checkpoint_path=checkpoint_path
    )

    assert len(history["train_loss"]) > 0

    assert len(history["train_loss"]) == len(
        history["val_loss"]
    )

    assert all(
        math.isfinite(value)
        for value in history["train_loss"]
    )

    assert all(
        math.isfinite(value)
        for value in history["val_loss"]
    )

    print("PASS: training history")

    # check whether training loss decreased
    print(
        "Initial training loss:",
        history["train_loss"][0]
    )

    print(
        "Lowest training loss:",
        min(history["train_loss"])
    )

    # test 4: checkpoint
    assert checkpoint_path.exists()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    assert math.isclose(
        checkpoint["val_loss"],
        min(history["val_loss"]),
        rel_tol=1e-5
    )

    # verify that the best model was restored
    for name, value in model.state_dict().items():

        torch.testing.assert_close(
            value.cpu(),
            checkpoint["model_state_dict"][name]
        )

    print("PASS: checkpoint")
    print("PASS: best model restoration")

    # generate predictions using the trained model
    model.eval()

    with torch.no_grad():

        output = model(
            val_batch["subject_info"],
            val_batch["history"],
            val_batch["history_lengths"],
            val_batch["hr0"],
            val_batch["recovery_times"]
        )

    # test 5: plotting
    plot_loss(
        history,
        save_path=results_dir / "loss.png",
        show=False
    )

    plot_recovery(
        output,
        val_batch,
        save_path=results_dir / "recovery.png",
        show=False
    )

    plot_demand(
        output,
        val_batch,
        save_path=results_dir / "demand.png",
        show=False
    )

    for filename in (
        "loss.png",
        "recovery.png",
        "demand.png"
    ):

        path = results_dir / filename

        assert path.exists()
        assert path.stat().st_size > 0

    print("PASS: plotting")
    print("PASS: trainer integration")


if __name__ == "__main__":
    main()