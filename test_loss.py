import torch

from ode.loss import (
    masked_mse,
    embedding_regularization,
    recovery_loss,
)


def main():
    # synthetic data: two tests with different recovery lengths
    predicted_hr = torch.tensor([
        [160.0, 140.0, 120.0],
        [155.0, 135.0, 999.0]
    ], requires_grad=True)

    target_hr = torch.tensor([
        [160.0, 142.0, 124.0],
        [155.0, 141.0, float('nan')]
    ])

    recovery_mask = torch.tensor([
        [True, True, True],
        [True, True, False]
    ])

    embedding = torch.ones(2, 16, requires_grad=True)
    lambda_z = 0.001

    # test 1: compare mse with the manual calculation
    original_mask = recovery_mask.clone()
    mse = masked_mse(predicted_hr, target_hr, recovery_mask)
    torch.testing.assert_close(mse, torch.tensor(23.0))
    print(f'HR MSE: {mse.item():.6f}')

    # test 2: check embedding regularization and total loss
    z_loss = embedding_regularization(embedding)
    torch.testing.assert_close(z_loss, torch.tensor(1.0))
    loss = recovery_loss(
        predicted_hr, target_hr, embedding, recovery_mask, lambda_z
    )
    torch.testing.assert_close(loss, torch.tensor(23.001))
    assert loss.ndim == 0
    print(f'Embedding loss: {z_loss.item():.6f}')
    print(f'Total loss: {loss.item():.6f}')

    # test 3: change initial conditions and padding only
    with torch.no_grad():
        changed = predicted_hr.clone()
        changed[:, 0] = -500.0
        changed[1, 2] = float('nan')
        changed_mse = masked_mse(changed, target_hr, recovery_mask)
        torch.testing.assert_close(changed_mse, mse)
        assert torch.equal(recovery_mask, original_mask)
    print('PASS: padding, NaN padding, initial HR and mask invariance')

    # test 4: check perfect predictions and disabled regularization
    perfect = masked_mse(target_hr, target_hr, recovery_mask)
    torch.testing.assert_close(perfect, torch.tensor(0.0))
    no_reg = recovery_loss(
        predicted_hr, target_hr, None, recovery_mask, lambda_z=0.0
    )
    torch.testing.assert_close(no_reg, mse)
    print('PASS: perfect prediction and disabled regularization')

    # test 5: verify the exact gradients
    loss.backward()
    expected_hr_grad = torch.tensor([
        [0.0, -1.0, -2.0],
        [0.0, -6.0, 0.0]
    ])
    expected_z_grad = torch.full_like(embedding, 0.0000625)
    torch.testing.assert_close(predicted_hr.grad, expected_hr_grad)
    torch.testing.assert_close(embedding.grad, expected_z_grad)
    print('HR gradients:')
    print(predicted_hr.grad)
    print(f'Embedding gradient: {embedding.grad[0, 0].item():.7f}')
    print('PASS: gradients')

    # test 6: reject invalid data instead of returning a misleading loss
    invalid_mask = recovery_mask.clone()
    invalid_mask[1, 1:] = False
    invalid_target = target_hr.clone()
    invalid_target[0, 1] = float('nan')

    for target, mask in [
        (target_hr, invalid_mask),
        (invalid_target, recovery_mask),
        (target_hr[:, :2], recovery_mask),
    ]:
        try:
            masked_mse(predicted_hr, target, mask)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid input must raise ValueError')
    print('PASS: invalid inputs')
    print('PASS: all loss tests')


if __name__ == '__main__':
    main()
