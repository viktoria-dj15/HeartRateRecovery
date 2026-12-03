import torch

from ode.config import LAMBDA_EMBEDDING


def masked_mse(
    predicted_hr,
    target_hr,
    recovery_mask
):

    # validate input dimensions
    if (
        predicted_hr.ndim != 2
        or predicted_hr.shape != target_hr.shape
    ):
        raise ValueError(
            "predicted_hr and target_hr must "
            "have the same (B, T) shape"
        )

    if recovery_mask.shape != predicted_hr.shape:
        raise ValueError(
            "recovery_mask must have shape (B, T)"
        )

    if (
        predicted_hr.shape[0] == 0
        or predicted_hr.shape[1] < 2
    ):
        raise ValueError(
            "at least one test and one future "
            "sample are required"
        )

    # create mask of valid recovery samples
    valid = recovery_mask.to(
        device=predicted_hr.device,
        dtype=torch.bool
    ).clone()

    # exclude the known initial heart rate
    valid[:, 0] = False

    # count valid samples for each test
    counts = valid.sum(dim=1)

    if torch.any(counts == 0):
        raise ValueError(
            "each test must contain at least "
            "one valid future sample"
        )

    # move targets to prediction device and dtype
    target_hr = target_hr.to(
        device=predicted_hr.device,
        dtype=predicted_hr.dtype
    )

    # validate heart rate values
    if (
        not torch.isfinite(predicted_hr[valid]).all()
        or not torch.isfinite(target_hr[valid]).all()
    ):
        raise ValueError(
            "valid heart rate values must be finite"
        )

    # replace padded values before subtraction
    pred = predicted_hr.masked_fill(
        ~valid, 0.0
    )

    target = target_hr.masked_fill(
        ~valid, 0.0
    )

    # calculate squared prediction error
    squared_error = (pred - target).square()

    # calculate mse separately for each test
    mse_per_test = (
        squared_error.sum(dim=1) / counts
    )

    # give every test equal weight
    return mse_per_test.mean()


def embedding_regularization(embedding):

    # validate embedding dimensions
    if (
        embedding.ndim != 2
        or embedding.numel() == 0
    ):
        raise ValueError(
            "embedding must be a nonempty "
            "(B, embedding_dim) tensor"
        )

    if not torch.isfinite(embedding).all():
        raise ValueError(
            "embedding must be finite"
        )

    # calculate mean squared embedding magnitude
    return embedding.square().mean()


def recovery_loss(
    predicted_hr,
    target_hr,
    embedding,
    recovery_mask,
    lambda_z=LAMBDA_EMBEDDING
):

    # validate regularization coefficient
    if not 0 <= lambda_z < float("inf"):
        raise ValueError(
            "lambda_z must be finite and nonnegative"
        )

    # calculate heart rate prediction loss
    hr_loss = masked_mse(
        predicted_hr,
        target_hr,
        recovery_mask
    )

    # allow training without regularization
    if lambda_z == 0:
        return hr_loss

    # validate embedding batch size
    if (
        embedding is None
        or embedding.ndim != 2
        or embedding.shape[0] != predicted_hr.shape[0]
    ):
        raise ValueError(
            "embedding must have shape "
            "(B, embedding_dim)"
        )

    # calculate embedding regularization
    z_loss = embedding_regularization(
        embedding
    )

    # calculate total loss
    loss = hr_loss + lambda_z * z_loss

    return loss