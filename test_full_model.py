import torch

from torch.nn.utils.rnn import pad_sequence
from ode.ode import ODEModel
from ode.loss import recovery_loss


def main():

    torch.manual_seed(0)
    torch.set_num_threads(1)

    model = ODEModel(step_size=1.0)
    model.train()

    # synthetic subject information
    subject_info = torch.randn(3, 4)
    subject_info[:, 3] = torch.tensor([0., 1., 0.])

    # different history lengths
    history_lengths = torch.tensor([361, 820, 1060])

    sequences = []

    for n in history_lengths.tolist():

        hr = torch.linspace(-0.5, 1.5, n)

        activity = torch.zeros(n)
        activity[n // 2:] = 1

        sequences.append(
            torch.stack((hr, activity), dim=-1)
        )

    history = pad_sequence(
        sequences,
        batch_first=True
    )

    # initial heart rate in bpm
    hr0 = torch.tensor([160., 155., 165.])

    # recovery time grid
    recovery_times = torch.arange(
        181, dtype=torch.float32
    )

    # synthetic recovery targets
    target_hr = 85 + (
        hr0[:, None] - 85
    ) * torch.exp(-recovery_times / 60)

    recovery_mask = torch.ones_like(
        target_hr, dtype=torch.bool
    )

    # simulate different recovery lengths
    recovery_mask[1, 151:] = False
    recovery_mask[2, 121:] = False

    # test 1: full forward pass
    output = model(
        subject_info,
        history,
        history_lengths,
        hr0,
        recovery_times
    )

    predicted_hr = output["predicted_hr"]
    predicted_d = output["predicted_d"]
    embedding = output["embedding"]

    assert predicted_hr.shape == (3, 181)
    assert predicted_d.shape == (3, 181)
    assert embedding.shape == (3, 16)

    assert torch.isfinite(predicted_hr).all()
    assert torch.isfinite(predicted_d).all()

    print("HR shape:", predicted_hr.shape)
    print("Embedding shape:", embedding.shape)
    print("PASS: forward pass")

    # test 2: initial conditions
    torch.testing.assert_close(
        predicted_hr[:, 0], hr0
    )

    torch.testing.assert_close(
        predicted_d[:, 0],
        output["parameters"]["d0"]
    )

    print("PASS: initial conditions")

    # test 3: loss calculation
    loss = recovery_loss(
        predicted_hr,
        target_hr,
        embedding,
        recovery_mask,
        lambda_z=0.0
    )

    assert torch.isfinite(loss)
    assert loss.item() >= 0

    print("Loss:", loss.item())
    print("PASS: loss calculation")

    # test 4: backpropagation
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    optimizer.zero_grad()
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

    # test 5: optimizer updates
    before = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
    }

    optimizer.step()

    for prefix in ("encoder.", "decoder."):

        assert any(
            not torch.equal(before[name], p.detach())
            for name, p in model.named_parameters()
            if name.startswith(prefix)
        )

    assert all(
        torch.isfinite(p).all()
        for p in model.parameters()
    )

    print("PASS: optimizer update")
    print("PASS: full model integration")


if __name__ == "__main__":
    main()