import torch

from torch.nn.utils.rnn import pad_sequence
from ode.encoder import Encoder


def main():

    torch.manual_seed(0)
    torch.set_num_threads(1)

    # Initialize encoder
    model = Encoder()

    # Three different sequence lengths
    lengths = torch.tensor([
        361,
        820,
        1060
    ])

    sequences = []

    # Generate synthetic data
    for n in lengths.tolist():

        hr = torch.linspace(
            -0.5,
            1.5,
            n
        )

        activity = torch.zeros(n)
        activity[n // 2:] = 1

        sequence = torch.stack(
            (hr, activity),
            dim=-1
        )

        sequences.append(sequence)

    # Right padding
    history = pad_sequence(
        sequences,
        batch_first=True
    )

    # Synthetic standardized subject data
    subject_info = torch.randn(3, 4)

    subject_info[:, 3] = torch.tensor([
        0.0,
        1.0,
        0.0
    ])

    # Forward pass
    z = model(
        subject_info,
        history,
        lengths
    )

    # TEST 1: Output dimensions
    assert z.shape == (3, 16)
    assert torch.isfinite(z).all()

    with torch.no_grad():

        # TEST 2:
        # Individual vs batched encoding
        for i, n in enumerate(
            lengths.tolist()
        ):

            single = model(
                subject_info[i:i+1],
                history[i:i+1, :n],
                lengths[i:i+1]
            )

            torch.testing.assert_close(
                z[i:i+1],
                single,
                atol=1e-5,
                rtol=1e-4
            )

        # TEST 3:
        # Padding invariance
        changed = history.clone()

        changed[0, lengths[0]:] = 123.0

        z_changed = model(
            subject_info,
            changed,
            lengths
        )

        torch.testing.assert_close(
            z,
            z_changed
        )

    # TEST 4:
    # Gradient propagation
    loss = z.square().mean()

    loss.backward()

    assert all(
        p.grad is not None
        and torch.isfinite(p.grad).all()
        for p in model.parameters()
    )

    # TEST 5:
    # Reject empty sequences
    try:
        model(
            subject_info,
            history,
            torch.tensor([0, 820, 1060])
        )

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Zero length must be rejected"
        )

    print("Embedding:", z.shape)

    print(
        "PASS: shapes, padding invariance, "
        "single/batch equivalence, gradients, "
        "invalid lengths"
    )


if __name__ == "__main__":
    main()