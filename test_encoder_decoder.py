import torch

from torch.nn.utils.rnn import pad_sequence

from ode.encoder import Encoder
from ode.decoder import Decoder


def main():

    torch.manual_seed(0)
    torch.set_num_threads(1)

    # initialize models
    encoder = Encoder()

    decoder = Decoder(
        dim_embedding=encoder.dim_embedding
    )

    # variable sequence lengths
    lengths = torch.tensor([
        361,
        820,
        1060
    ])

    sequences = []

    # generate synthetic histories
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

    # right padding
    history = pad_sequence(
        sequences,
        batch_first=True
    )

    # synthetic standardized subject features
    subject_info = torch.randn(3, 4)

    subject_info[:, 3] = torch.tensor([
        0.0,
        1.0,
        0.0
    ])

    # encoder forward pass
    z = encoder(
        subject_info,
        history,
        lengths
    )

    print("Embedding shape:", z.shape)

    # decoder forward pass
    params, d0, recovery_demand = decoder(z)

    for name, value in params.items():

        print(
            name,
            value.detach()
        )

    print("D0:", d0.detach())

    print(
        "Recovery demand:",
        recovery_demand.detach()
    )

    # synthetic objective
    loss = (
        (params["A"] / 5.0).square().mean()
        + (params["B"] / 5.0).square().mean()
        + (params["alpha"] / 3.0).square().mean()
        + (params["beta"] / 3.0).square().mean()
        + (params["hr_min"] / 90.0).square().mean()
        + (params["hr_max"] / 210.0).square().mean()
        + (d0 / 200.0).square().mean()
        + (recovery_demand / 250.0).square().mean()
    )

    # propagate gradients through both models
    loss.backward()

    for model in (encoder, decoder):

        assert all(
            p.grad is not None
            and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )

    print(
        "PASS: encoder and decoder integration"
    )


if __name__ == "__main__":
    main()