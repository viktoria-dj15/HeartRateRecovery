import torch
#za podatke sa eksperimenta, trenurtno nemamo
from ode.ode import ODEModel
from ode.loss import recovery_loss


def test_real_batch(batch):

    torch.manual_seed(42)

    model = ODEModel()
    model.train()

    # extract real data
    subject_info = batch["subject_info"]
    history = batch["history"]
    history_lengths = batch["history_lengths"]
    hr0 = batch["hr0"]
    recovery_times = batch["recovery_times"]
    target_hr = batch["target_hr"]
    recovery_mask = batch["recovery_mask"]

    # check input dimensions
    print("Subject info:", subject_info.shape)
    print("History:", history.shape)
    print("History lengths:", history_lengths)
    print("Target HR:", target_hr.shape)

    # forward pass
    output = model(
        subject_info,
        history,
        history_lengths,
        hr0,
        recovery_times
    )

    predicted_hr = output["predicted_hr"]

    assert predicted_hr.shape == target_hr.shape
    assert torch.isfinite(predicted_hr).all()

    print("Predicted HR:", predicted_hr.shape)
    print("PASS: forward pass")

    # check initial conditions
    torch.testing.assert_close(
        predicted_hr[:, 0], hr0
    )

    print("PASS: initial conditions")

    # calculate loss
    loss = recovery_loss(
        predicted_hr,
        target_hr,
        output["embedding"],
        recovery_mask,
        lambda_z=0.0
    )

    assert torch.isfinite(loss)

    print("Loss:", loss.item())
    print("PASS: loss calculation")

    # check gradients
    model.zero_grad()
    loss.backward()

    for name, module in [
        ("encoder", model.encoder),
        ("decoder", model.decoder)
    ]:

        gradients = [
            p.grad for p in module.parameters()
            if p.requires_grad
        ]

        assert gradients
        assert all(g is not None for g in gradients)
        assert all(
            torch.isfinite(g).all()
            for g in gradients
        )

        assert any(
            g.abs().sum().item() > 0
            for g in gradients
        )

        print(f"PASS: {name} gradients")

    print("PASS: real data integration")