import math
import random

from . import config


def split_by_subject(subject_ids):

    subject_ids = list(subject_ids)

    # collect unique subject identifiers
    unique_subjects = list(
        dict.fromkeys(subject_ids)
    )

    n_subjects = len(unique_subjects)

    if n_subjects < 3:
        raise ValueError(
            "at least three subjects are required"
        )

    ratios = (
        config.TRAIN_RATIO,
        config.VAL_RATIO,
        config.TEST_RATIO
    )

    if (
        any(ratio <= 0 for ratio in ratios)
        or not math.isclose(sum(ratios), 1.0)
    ):
        raise ValueError("invalid split ratios")

    # reproducible subject-level shuffle
    rng = random.Random(config.RANDOM_SEED)
    rng.shuffle(unique_subjects)

    # calculate split sizes
    n_train = max(
        1,
        round(n_subjects * config.TRAIN_RATIO)
    )

    n_train = min(n_train, n_subjects - 2)

    n_val = max(
        1,
        round(n_subjects * config.VAL_RATIO)
    )

    n_val = min(
        n_val,
        n_subjects - n_train - 1
    )

    # separate subject identifiers
    train_subjects = set(
        unique_subjects[:n_train]
    )

    val_subjects = set(
        unique_subjects[n_train:n_train + n_val]
    )

    test_subjects = set(
        unique_subjects[n_train + n_val:]
    )

    # prevent data leakage
    assert train_subjects.isdisjoint(val_subjects)
    assert train_subjects.isdisjoint(test_subjects)
    assert val_subjects.isdisjoint(test_subjects)

    # map subject identifiers to dataset indices
    train_indices = [
        i for i, subject in enumerate(subject_ids)
        if subject in train_subjects
    ]

    val_indices = [
        i for i, subject in enumerate(subject_ids)
        if subject in val_subjects
    ]

    test_indices = [
        i for i, subject in enumerate(subject_ids)
        if subject in test_subjects
    ]

    assert (
        len(train_indices)
        + len(val_indices)
        + len(test_indices)
        == len(subject_ids)
    )

    print("dataset split:")
    print("train subjects:", len(train_subjects))
    print("validation subjects:", len(val_subjects))
    print("test subjects:", len(test_subjects))

    return train_indices, val_indices, test_indices