import copy
from pathlib import Path

import torch

from . import config
from .loss import recovery_loss


class Trainer:

    def __init__(self, model, device=None):

        # select device
        self.device = torch.device(
            device if device is not None else
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = model.to(self.device)

        # initialize optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.LEARNING_RATE
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=config.LR_GAMMA,
            patience=config.LR_PATIENCE
        )

        self.lambda_z = config.LAMBDA_EMBEDDING

        # store training history
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": [],
            "gradient_norm": []
        }

    def prepare_batch(self, batch):

        # move model inputs to the selected device
        keys = (
            "subject_info",
            "history",
            "history_lengths",
            "hr0",
            "recovery_times",
            "target_hr",
            "recovery_mask"
        )

        return {
            key: batch[key].to(self.device)
            for key in keys
        }

    def forward_batch(self, batch):

        # generate heart rate prediction
        output = self.model(
            batch["subject_info"],
            batch["history"],
            batch["history_lengths"],
            batch["hr0"],
            batch["recovery_times"]
        )

        # calculate recovery loss
        loss = recovery_loss(
            predicted_hr=output["predicted_hr"],
            target_hr=batch["target_hr"],
            embedding=output["embedding"],
            recovery_mask=batch["recovery_mask"],
            lambda_z=self.lambda_z
        )

        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")

        return loss

    def train_epoch(self, train_loader):

        self.model.train()

        total_loss = 0.0
        total_samples = 0
        total_gradient_norm = 0.0
        total_batches = 0

        for batch in train_loader:

            batch = self.prepare_batch(batch)

            # reset gradients
            self.optimizer.zero_grad()

            # forward pass
            loss = self.forward_batch(batch)

            # backpropagation
            loss.backward()

            # prevent excessively large gradients
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=5.0,
                error_if_nonfinite=True
            )

            # monitor gradient magnitude before clipping
            total_gradient_norm += gradient_norm.item()
            total_batches += 1

            # update model weights
            self.optimizer.step()

            batch_size = batch["subject_info"].shape[0]

            total_loss += loss.item() * batch_size
            total_samples += batch_size

        if total_samples == 0:
            raise ValueError("empty training dataset")

        self.history["gradient_norm"].append(
            total_gradient_norm / total_batches
        )

        return total_loss / total_samples

    @torch.no_grad()
    def validate_epoch(self, val_loader):

        self.model.eval()

        total_loss = 0.0
        total_samples = 0

        for batch in val_loader:

            batch = self.prepare_batch(batch)

            loss = self.forward_batch(batch)

            batch_size = batch["subject_info"].shape[0]

            total_loss += loss.item() * batch_size
            total_samples += batch_size

        if total_samples == 0:
            raise ValueError("empty validation dataset")

        return total_loss / total_samples

    def save_checkpoint(self, path, epoch, val_loss):

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "val_loss": val_loss,
            "history": self.history
        }, path)

    def fit(
            self,
            train_loader,
            val_loader,
            num_epochs=config.NUM_EPOCHS,
            patience=config.PATIENCE,
            checkpoint_path="checkpoints/best_model.pt"
    ):

        if num_epochs < 1 or patience < 1:
            raise ValueError("invalid training configuration")

        best_val_loss = float("inf")

        best_model_state = None
        best_optimizer_state = None
        best_scheduler_state = None

        epochs_without_improvement = 0

        for epoch in range(1, num_epochs + 1):

            # store the learning rate used in this epoch
            current_lr = self.optimizer.param_groups[0]["lr"]

            # training and validation
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate_epoch(val_loader)

            # store training history
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["learning_rate"].append(current_lr)

            print(
                f"epoch {epoch:03d}/{num_epochs} | "
                f"train loss: {train_loss:.4f} | "
                f"val loss: {val_loss:.4f} | "
                f"lr: {current_lr:.8f} | "
                f"grad norm: {self.history['gradient_norm'][-1]:.4f}",
                flush=True
            )

            # reduce learning rate when validation loss stops improving
            self.scheduler.step(val_loss)

            # save the best validation model
            if val_loss < best_val_loss:

                best_val_loss = val_loss

                best_model_state = copy.deepcopy(
                    self.model.state_dict()
                )

                best_optimizer_state = copy.deepcopy(
                    self.optimizer.state_dict()
                )

                best_scheduler_state = copy.deepcopy(
                    self.scheduler.state_dict()
                )

                epochs_without_improvement = 0

                self.save_checkpoint(
                    checkpoint_path,
                    epoch,
                    val_loss
                )

                print("best model saved")

            else:

                epochs_without_improvement += 1

            # early stopping
            if epochs_without_improvement >= patience:
                print(
                    f"early stopping at epoch {epoch}"
                )

                break

        # restore the best training state
        self.model.load_state_dict(best_model_state)

        self.optimizer.load_state_dict(
            best_optimizer_state
        )

        self.scheduler.load_state_dict(
            best_scheduler_state
        )

        self.model.eval()

        print(
            f"best validation loss: {best_val_loss:.4f}"
        )

        return self.history