import argparse
import json
import math
import random
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from ode import config
from ode.ode import ODEModel
from ode.trainer import Trainer
from ode.evaluation import evaluate_model
from examples.plotting import plot_loss, plot_recovery, plot_demand


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--loaders', default='ode.data:create_dataloaders')
    parser.add_argument('--epochs', type=int, default=config.NUM_EPOCHS)
    parser.add_argument('--device', default=None)
    parser.add_argument('--output', default='results/physionet')
    args = parser.parse_args()

    # set random seeds
    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)

    # use the existing data preparation pipeline
    module_name, function_name = args.loaders.split(':', 1)
    create_loaders = getattr(import_module(module_name), function_name)
    train_loader, val_loader, test_loader = create_loaders()

    # initialize the model and trainer
    model = ODEModel(step_size=config.ODE_STEP_SIZE)
    trainer = Trainer(model, device=args.device)
    print('Device:', trainer.device)

    # create the output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # train and restore the best validation checkpoint
    history = trainer.fit(
        train_loader,
        val_loader,
        num_epochs=args.epochs,
        patience=config.PATIENCE,
        checkpoint_path=output_dir / 'best_model.pt'
    )

    # save training history and the loss plot
    with (output_dir / 'history.json').open('w', encoding='utf-8') as f:
        json.dump(history, f, indent=4)

    plot_loss(history, save_path=output_dir / 'loss.png', show=False)

    # evaluate the final model on the held-out test set
    metrics = evaluate_model(model, test_loader, device=trainer.device)
    metrics = {
        key: value if math.isfinite(value) else None
        for key, value in metrics.items()
    }

    with (output_dir / 'test_metrics.json').open('w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4, allow_nan=False)

    print('\nTest metrics:')
    for key, value in metrics.items():
        print(f'{key}: {value}')

    # visualize one held-out test example
    batch = trainer.prepare_batch(next(iter(test_loader)))
    model.eval()
    with torch.no_grad():
        prediction = model(
            batch['subject_info'],
            batch['history'],
            batch['history_lengths'],
            batch['hr0'],
            batch['recovery_times']
        )

    plot_recovery(prediction, batch, save_path=output_dir / 'recovery.png', show=False)
    plot_demand(prediction, batch, save_path=output_dir / 'demand.png', show=False)
    print('\nResults saved to:', output_dir)


if __name__ == '__main__':
    main()
