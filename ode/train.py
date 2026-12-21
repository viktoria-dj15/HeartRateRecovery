import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from ode import config, effort_features
from ode.ode import ODEModel
from ode.trainer import Trainer
from ode.evaluation import evaluate_model

from ode.recovery_data import (
    read_dataset,
    split_by_subject,
    fit_normalizer,
    make_dataloaders
)

from examples.plotting import (
    plot_loss,
    plot_recovery,
    plot_demand
)


def save_json(data, path):
    with Path(path).open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, allow_nan=False)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--data',
        type=Path,
        required=True
    )

    parser.add_argument(
        '--epochs',
        type=int,
        default=config.NUM_EPOCHS
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=config.BATCH_SIZE
    )

    parser.add_argument(
        '--device',
        default=None
    )

    parser.add_argument(
        '--output',
        default='results/physionet'
    )

    parser.add_argument(
        '--evaluate-test',
        action='store_true'
    )

    args = parser.parse_args()

    # set random seeds
    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)

    # create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # load existing dataset splits
    splits = {
        'train': read_dataset(args.data / 'train.npz'),
        'val': read_dataset(args.data / 'val.npz'),
        'test': read_dataset(args.data / 'test.npz')
    }

    for name, samples in splits.items():

        if not samples:
            raise ValueError(f'empty {name} dataset')

        if any(
                str(s['source']).lower() == 'polar'
                for s in samples
        ):
            raise ValueError('unexpected polar data')

    subject_groups = {}

    for name, subset in splits.items():

        subjects = sorted({
            str(s['subject_id']) for s in subset
        })

        subject_groups[name] = subjects

        print(
            f'{name}: {len(subset)} recordings, '
            f'{len(subjects)} subjects'
        )

    # verify that subjects do not overlap
    train_ids = set(subject_groups['train'])
    val_ids = set(subject_groups['val'])
    test_ids = set(subject_groups['test'])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # save subject split
    save_json(
        subject_groups,
        output_dir / 'subject_split.json'
    )

    # fit normalization on training data only
    normalizer = fit_normalizer(splits['train'])
    if config.USE_ENGINEERED_FEATURES:
        normalizer['effort'] = effort_features.fit(
            splits['train'], intensity=config.USE_RELATIVE_INTENSITY)
        print('Effort inputs:', normalizer['effort']['names'])
    print('Effort features:', config.USE_ENGINEERED_FEATURES)

    save_json(
        normalizer,
        output_dir / 'normalizer.json'
    )

    # create dataloaders
    loaders = make_dataloaders(
        splits,
        normalizer,
        batch_size=args.batch_size,
        seed=config.RANDOM_SEED
    )

    train_loader = loaders['train']
    val_loader = loaders['val']
    test_loader = loaders['test']

    # verify batch compatibility
    batch = next(iter(val_loader))

    required_keys = (
        'subject_info',
        'history',
        'history_lengths',
        'hr0',
        'recovery_times',
        'target_hr',
        'recovery_mask'
    )

    print('\nbatch shapes:')

    for key in required_keys:
        print(key, batch[key].shape)

    if not torch.isclose(
        batch['recovery_times'][0],
        batch['recovery_times'].new_tensor(0.0)
    ):
        raise ValueError('recovery must start at zero')

    if not batch['recovery_mask'][:, 0].all():
        raise ValueError('invalid initial heart rate')

    # initialize model
    model = ODEModel(
        step_size=config.ODE_STEP_SIZE,
        use_engineered_features=config.USE_ENGINEERED_FEATURES,
        effort_dim=len(normalizer.get('effort', {}).get('names', effort_features.NAMES)),
        biexponential=config.USE_BIEXPONENTIAL_DEMAND
    )

    print('Biexponential demand:', model.decoder.biexponential)

    # initialize trainer
    trainer = Trainer(
        model,
        device=args.device
    )

    print('\ndevice:', trainer.device)
    print('starting training\n')

    # train and restore best validation model
    history = trainer.fit(
        train_loader,
        val_loader,
        num_epochs=args.epochs,
        patience=config.PATIENCE,
        checkpoint_path=output_dir / 'best_model.pt'
    )

    # save training history
    save_json(
        history,
        output_dir / 'history.json'
    )

    plot_loss(
        history,
        save_path=output_dir / 'loss.png',
        show=False
    )

    # evaluate the selected dataset
    if args.evaluate_test:
        evaluation_loader = test_loader
        evaluation_name = 'test'
    else:
        evaluation_loader = val_loader
        evaluation_name = 'validation'

    metrics = evaluate_model(
        model,
        evaluation_loader,
        device=trainer.device
    )

    # replace undefined metrics with null
    metrics = {
        key: value if math.isfinite(value) else None
        for key, value in metrics.items()
    }

    save_json(
        metrics,
        output_dir / f'{evaluation_name}_metrics.json'
    )

    print(f'\n{evaluation_name} metrics:')

    for key, value in metrics.items():
        print(f'{key}: {value}')

    # visualize recovery prediction
    batch = trainer.prepare_batch(
        next(iter(evaluation_loader))
    )

    model.eval()

    with torch.no_grad():

        prediction = model(
            batch['subject_info'],
            batch['history'],
            batch['history_lengths'],
            batch['hr0'],
            batch['recovery_times']
        )

    plot_recovery(
        prediction,
        batch,
        save_path=output_dir / 'recovery.png',
        show=False
    )

    plot_demand(
        prediction,
        batch,
        save_path=output_dir / 'demand.png',
        show=False
    )

    print('\nresults saved to:', output_dir)


if __name__ == '__main__':
    main()