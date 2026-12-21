import copy
from pathlib import Path

import torch

from . import config
from .training_terms import TimeWeights, spread_penalty
from .loss import recovery_loss, COMPONENT_KEYS


class Trainer:

    def __init__(self, model, device=None):

        # select device
        self.device = torch.device(
            device if device is not None else
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.LEARNING_RATE
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=config.LR_GAMMA,
            patience=config.LR_PATIENCE
        )
        self.lambda_z = config.LAMBDA_EMBEDDING
        self.lambda_bias = config.LAMBDA_BIAS
        self.lambda_dynamics = config.LAMBDA_DYNAMICS
        self.lambda_hrr = config.LAMBDA_HRR
        self.lambda_early = config.LAMBDA_EARLY
        self.dynamics_huber_delta = config.DYNAMICS_HUBER_DELTA

        self.time_weights = TimeWeights(self.device) if config.USE_ADAPTIVE_TIME_WEIGHTS else None
        self.reg_weight = config.PARAMETER_REG_WEIGHT if config.USE_PARAMETER_REGULARIZATION else 0.

        # preserve existing history keys and log loss contributions
        self.history = {
            'train_loss': [], 'val_loss': [],
            'time_weights': [], 'train_time_correction': [], 'train_spread_penalty': [],
            'learning_rate': [], 'gradient_norm': []
        }
        for split in ('train', 'val'):
            for key in COMPONENT_KEYS:
                self.history[f'{split}_{key}'] = []

    def prepare_batch(self, batch):
        # move the observed mask together with the existing model inputs
        keys = (
            'subject_info', 'history', 'history_lengths', 'hr0',
            'recovery_times', 'target_hr', 'recovery_mask',
            'recovery_observed_mask'
        )
        return {key: batch[key].to(self.device) for key in keys}

    def forward_batch(self, batch, *, training=False):
        output = self.model(
            batch['subject_info'], batch['history'], batch['history_lengths'],
            batch['hr0'], batch['recovery_times']
        )

        # use only retained measurements, not interpolated or padded targets
        valid = batch['recovery_mask'].bool()
        observed = batch['recovery_observed_mask'].bool()
        if valid.shape != observed.shape:
            raise ValueError('incompatible recovery masks')
        loss_mask = valid & observed
        if not loss_mask[:, 1:].any(dim=1).all():
            raise ValueError('recording without observed future targets')

        # retain t=0 for dynamics only if it is observed
        loss, self._last_loss_components = recovery_loss(
            predicted_hr=output['predicted_hr'],
            target_hr=batch['target_hr'],
            embedding=output['embedding'],
            recovery_mask=loss_mask,
            lambda_z=self.lambda_z,
            lambda_bias=self.lambda_bias,
            lambda_dynamics=self.lambda_dynamics,
            lambda_hrr=self.lambda_hrr,
            lambda_early=self.lambda_early,
            dynamics_huber_delta=self.dynamics_huber_delta,
            recovery_times=batch['recovery_times'],
            return_components=True
        )
        if training:
            correction = penalty = loss.new_zeros(())
            if self.time_weights is not None:
                correction = self.time_weights.correction(
                    output['predicted_hr'], batch['target_hr'], loss_mask, batch['recovery_times'])
            if self.reg_weight:
                penalty = self.reg_weight * spread_penalty(output['parameters'], batch['hr0'])
            loss = loss + correction + penalty
            self._last_loss_components.update(time_correction=correction.detach(),
                                              spread_penalty=penalty.detach())
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite loss')
        return loss

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        total_gradient_norm = 0.0
        total_batches = 0
        components = dict.fromkeys(COMPONENT_KEYS, 0.0)

        components.update(time_correction=0., spread_penalty=0.)
        if self.time_weights is not None:
            self.time_weights.begin()
            self.history['time_weights'].append(self.time_weights.weights.tolist())
        for batch in train_loader:
            batch = self.prepare_batch(batch)
            self.optimizer.zero_grad()
            loss = self.forward_batch(batch, training=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=5.0, error_if_nonfinite=True
            )
            total_gradient_norm += gradient_norm.item()
            total_batches += 1
            self.optimizer.step()
            batch_size = batch['subject_info'].shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            for key, value in self._last_loss_components.items():
                components[key] += value.item() * batch_size

        if total_samples == 0:
            raise ValueError('empty training dataset')
        if self.time_weights is not None:
            self.time_weights.finish()
        self.history['gradient_norm'].append(total_gradient_norm / total_batches)
        for key, value in components.items():
            self.history[f'train_{key}'].append(value / total_samples)
        return total_loss / total_samples

    @torch.no_grad()
    def validate_epoch(self, val_loader):
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        components = dict.fromkeys(COMPONENT_KEYS, 0.0)
        for batch in val_loader:
            batch = self.prepare_batch(batch)
            loss = self.forward_batch(batch)
            batch_size = batch['subject_info'].shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            for key, value in self._last_loss_components.items():
                components[key] += value.item() * batch_size
        if total_samples == 0:
            raise ValueError('empty validation dataset')
        for key, value in components.items():
            self.history[f'val_{key}'].append(value / total_samples)
        return total_loss / total_samples

    def save_checkpoint(self, path, epoch, val_loss):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'epoch': epoch,
            'time_bin_ends': config.TIME_BIN_ENDS,
            'next_time_weights': self.time_weights.weights.tolist() if self.time_weights else None,
            'parameter_reg_weight': self.reg_weight,
            'spread_floors': (config.OFFSET_STD_FLOOR, config.LOG_TAU_STD_FLOOR),
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'history': self.history,
            'loss_weights': {'embedding': self.lambda_z, 'bias': self.lambda_bias,
                             'dynamics': self.lambda_dynamics, 'hrr': self.lambda_hrr,
                             'early': self.lambda_early},
            'early_times': config.EARLY_TIMES,
            'early_tolerance': config.EARLY_TOLERANCE,
            'loss_experiment': config.LOSS_EXPERIMENT,
            'dynamics_penalty': 'multiscale_huber',
            'dynamics_scales': list(config.DYNAMICS_SCALES),
            'dynamics_tolerance': config.DYNAMICS_TOLERANCE,
            'dynamics_reference_interval': config.DYNAMICS_REFERENCE_INTERVAL,
            'hrr_times': list(config.HRR_TIMES),
            'hrr_tolerance': config.HRR_TOLERANCE,
            'dynamics_huber_delta': self.dynamics_huber_delta,
            'recent_pooling_windows': list(config.RECENT_POOLING_WINDOWS)
        }, path)

    def fit(self, train_loader, val_loader, num_epochs=config.NUM_EPOCHS,
            patience=config.PATIENCE, checkpoint_path='checkpoints/best_model.pt'):
        if num_epochs < 1 or patience < 1:
            raise ValueError('invalid training configuration')
        print(f'loss experiment: {config.LOSS_EXPERIMENT} | '
              f'bias: {self.lambda_bias} | multiscale: {self.lambda_dynamics} | '
              f'hrr: {self.lambda_hrr} | early: {self.lambda_early}', flush=True)
        best_val_loss = float('inf')
        best_model_state = None
        best_optimizer_state = None
        best_scheduler_state = None
        epochs_without_improvement = 0

        for epoch in range(1, num_epochs + 1):
            current_lr = self.optimizer.param_groups[0]['lr']
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate_epoch(val_loader)
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['learning_rate'].append(current_lr)

            print(
                f'epoch {epoch:03d}/{num_epochs} | '
                f'train loss: {train_loss:.4f} | val loss: {val_loss:.4f} | '
                f'lr: {current_lr:.8f} | '
                f'grad norm: {self.history["gradient_norm"][-1]:.4f}',
                flush=True
            )
            for split in ('train', 'val'):
                print(f'  {split} | mse: {self.history[f"{split}_hr_mse"][-1]:.4f} | '
                      f'bias mse: {self.history[f"{split}_bias_loss"][-1]:.4f} | '
                      f'weighted bias: {self.history[f"{split}_weighted_bias"][-1]:.4f} | '
                      f'abs bias: {self.history[f"{split}_mean_absolute_observed_bias"][-1]:.4f} | '
                      f'dynamics (raw): {self.history[f"{split}_dynamics_loss"][-1]:.4f} | '
                      f'dynamics (huber): {self.history[f"{split}_dynamics_huber_loss"][-1]:.4f} | '
                      f'multiscale: {self.history[f"{split}_multiscale_dynamics_loss"][-1]:.4f} | '
                      f'weighted multiscale: {self.history[f"{split}_weighted_dynamics"][-1]:.4f} | '
                      f'hrr: {self.history[f"{split}_hrr_loss"][-1]:.4f} | '
                      f'weighted hrr: {self.history[f"{split}_weighted_hrr"][-1]:.4f}',
                      flush=True)
                print('  ' + split + ' | coverage: ' + ' | '.join(
                    f'{key}={self.history[f"{split}_{key}"][-1]:.1%}'
                    for key in ('dynamics_10s_coverage', 'dynamics_20s_coverage',
                                'dynamics_30s_coverage', 'hrr_60s_coverage', 'hrr_120s_coverage')
                ), flush=True)
            self.scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_time_weights = copy.deepcopy(self.time_weights)
                best_model_state = copy.deepcopy(self.model.state_dict())
                best_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
                best_scheduler_state = copy.deepcopy(self.scheduler.state_dict())
                epochs_without_improvement = 0
                self.save_checkpoint(checkpoint_path, epoch, val_loss)
                print('best model saved')
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print(f'early stopping at epoch {epoch}')
                break

        # restore the best training state
        self.time_weights = best_time_weights
        self.model.load_state_dict(best_model_state)
        self.optimizer.load_state_dict(best_optimizer_state)
        self.scheduler.load_state_dict(best_scheduler_state)
        self.model.eval()
        print(f'best validation loss: {best_val_loss:.4f}')
        return self.history
