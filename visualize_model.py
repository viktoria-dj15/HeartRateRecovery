import argparse
import json
import math
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ode import config
from ode.ode import ODEModel
from ode.trainer import Trainer
from ode.evaluation import evaluate_model
from ode.recovery_data import read_dataset, RecoveryDataset, collate_recovery
from examples.plotting import plot_recovery, plot_demand, plot_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path,
                        default=Path('results/puni_trening/best_model.pt'))
    parser.add_argument('--data-dir', type=Path,
                        default=Path('data/processed_variable'))
    parser.add_argument('--normalizer', type=Path, default=None)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--sample', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default=None)
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--loss', action='store_true')
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()

    # use the original held-out dataset and training normalizer
    test_path = args.data_dir / 'test.npz'
    version = re.fullmatch(r'best_model(_\d+)', args.checkpoint.stem)
    suffix = version.group(1) if version else ''
    norm_path = args.normalizer or args.checkpoint.with_name(f'normalizer{suffix}.json')
    output_dir = args.output or args.checkpoint.parent / 'visualizations'
    for path in (test_path, norm_path, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(f'file not found: {path}')

    normalizer = json.loads(norm_path.read_text(encoding='utf-8'))
    samples = read_dataset(test_path)
    dataset = RecoveryDataset(samples, normalizer)
    if not 0 <= args.sample < len(dataset):
        raise IndexError(f'sample must be between 0 and {len(dataset) - 1}')
    if args.batch_size < 1:
        raise ValueError('batch size must be positive')

    test_loader = DataLoader(dataset, batch_size=args.batch_size,
                             shuffle=False, collate_fn=collate_recovery)
    sample_loader = DataLoader(Subset(dataset, [args.sample]), batch_size=1,
                               shuffle=False, collate_fn=collate_recovery)

    # restore the model using the original architecture
    model = ODEModel(step_size=config.ODE_STEP_SIZE)
    trainer = Trainer(model, device=args.device)
    checkpoint = torch.load(args.checkpoint, map_location=trainer.device,
                            weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError('expected a state dictionary or checkpoint dictionary')
    state_dict = checkpoint
    for key in ('model_state_dict', 'state_dict', 'model'):
        if key in checkpoint:
            state_dict = checkpoint[key]
            break
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # run inference on one held-out example
    batch = trainer.prepare_batch(next(iter(sample_loader)))
    with torch.no_grad():
        prediction = model(batch['subject_info'], batch['history'],
                           batch['history_lengths'], batch['hr0'],
                           batch['recovery_times'])
    # inspect learned physiological parameters
    print('\nPhysiological parameters:')

    for name, value in prediction['parameters'].items():
        print(f'{name}: {value.detach().cpu().tolist()}')

    print('\nInitial heart rate:', batch['hr0'].tolist())
    print('ODE step size:', model.step_size)

    print('\nPredicted HR (first 10):')
    print(prediction['predicted_hr'][0, :10])

    print('\nPredicted demand (first 10):')
    print(prediction['predicted_d'][0, :10])
    output_dir.mkdir(parents=True, exist_ok=True)
    sample = samples[args.sample]
    print('Device:', trainer.device)
    print('Checkpoint:', args.checkpoint)
    print('Test examples:', len(dataset))
    print('Sample:', args.sample)
    print('Subject:', sample['subject_id'])
    print('Workout:', sample['workout_id'])
    print('Context points:', len(sample['t_context']))
    print('Recovery points:', len(sample['t_recovery']))

    # use existing evaluation code for the selected sample and test set
    def save_metrics(loader, filename):
        raw = evaluate_model(model, loader, device=trainer.device)
        metrics = {k: float(v) if math.isfinite(float(v)) else None
                   for k, v in raw.items()}
        print(f'\n{filename}:')
        for key, value in metrics.items():
            print(f'{key}: {value}')
        (output_dir / filename).write_text(
            json.dumps(metrics, indent=4, allow_nan=False), encoding='utf-8')

    save_metrics(sample_loader, f'metrics_sample_{args.sample}.json')
    if args.evaluate:
        save_metrics(test_loader, 'test_metrics.json')

    # save the existing recovery and demand plots
    plot_recovery(prediction, batch,
                  save_path=output_dir / f'recovery_sample_{args.sample}.png',
                  show=not args.no_show)
    plot_demand(prediction, batch,
                save_path=output_dir / f'demand_sample_{args.sample}.png',
                show=not args.no_show)

    if args.loss:
        history_path = args.checkpoint.with_name(f'history{suffix}.json')
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding='utf-8'))
            plot_loss(history, save_path=output_dir / 'loss.png',
                      show=not args.no_show)
        else:
            print('Training history not found:', history_path)

    print('\nResults saved to:', output_dir)


if __name__ == '__main__':
    main()
