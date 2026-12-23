
"""
S FOUNDATION MODEL
PHASE 7 — TRAINING ENGINE

Responsibilities:
- Connect model and datasets
- Execute forward and backward passes
- Calculate language-model loss
- Update model parameters
- Validate model performance
- Save and resume checkpoints
- Track training progress

IMPORTANT:
This engine does not automatically start training.
The official Phase 7 architecture is not hardware-ready.
Use only the experimental configuration for development.
"""

import os
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ============================================================
# 1. TRAINING CONFIGURATION
# ============================================================

@dataclass
class TrainingConfig:

    epochs: int = 1

    batch_size: int = 1

    learning_rate: float = 0.0001

    weight_decay: float = 0.01

    gradient_accumulation_steps: int = 1

    max_gradient_norm: float = 1.0

    max_steps: int = 0

    validation_interval: int = 100

    checkpoint_interval: int = 100

    checkpoint_directory: str = "checkpoints"

    num_workers: int = 0

    use_mixed_precision: bool = True


# ============================================================
# 2. TRAINING ENGINE
# ============================================================

class TrainingEngine:

    def __init__(
        self,
        model,
        train_dataset,
        validation_dataset=None,
        config=None,
        device=None
    ):

        self.config = config or TrainingConfig()

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.device = torch.device(self.device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        if self.config.epochs <= 0:
            raise ValueError("Epochs must be positive.")

        if self.config.batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if self.config.gradient_accumulation_steps <= 0:
            raise ValueError(
                "Gradient accumulation steps must be positive."
            )

        if self.config.learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        self.model = model.to(self.device)

        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset

        self.train_loader = self._create_loader(
            train_dataset
        )

        self.validation_loader = None

        if validation_dataset is not None:

            self.validation_loader = self._create_loader(
                validation_dataset
            )

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )

        self.use_amp = (
            self.config.use_mixed_precision
            and self.device.type == "cuda"
        )

        self.scaler = torch.cuda.amp.GradScaler(
            enabled=self.use_amp
        )

        self.global_step = 0
        self.current_epoch = 0

        self.training_history = []

        os.makedirs(
            self.config.checkpoint_directory,
            exist_ok=True
        )

    # ========================================================
    # 3. DATA LOADER
    # ========================================================

    def _create_loader(self, dataset):

        if isinstance(dataset, DataLoader):
            return dataset

        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda"
        )

    # ========================================================
    # 4. PREPARE BATCH
    # ========================================================

    def _prepare_batch(self, batch):

        if not isinstance(batch, dict):
            raise TypeError(
                "Each dataset batch must be a dictionary."
            )

        if "input_ids" not in batch:
            raise KeyError(
                "Dataset batch is missing input_ids."
            )

        if "labels" not in batch:
            raise KeyError(
                "Dataset batch is missing labels."
            )

        input_ids = batch["input_ids"].to(
            self.device,
            dtype=torch.long
        )

        labels = batch["labels"].to(
            self.device,
            dtype=torch.long
        )

        return input_ids, labels

    # ========================================================
    # 5. CALCULATE LANGUAGE MODEL LOSS
    # ========================================================

    def _calculate_loss(self, logits, labels):

        if logits.shape[:2] != labels.shape:
            raise ValueError(
                "Model output and labels have incompatible shapes."
            )

        vocabulary_size = logits.shape[-1]

        loss = F.cross_entropy(
            logits.reshape(-1, vocabulary_size),
            labels.reshape(-1),
            ignore_index=-100
        )

        return loss

    # ========================================================
    # 6. SAVE CHECKPOINT
    # ========================================================

    def save_checkpoint(self, filename=None):

        if filename is None:

            filename = (
                f"checkpoint_step_{self.global_step}.pt"
            )

        path = os.path.join(
            self.config.checkpoint_directory,
            filename
        )

        temporary_path = path + ".tmp"

        checkpoint = {

            "model_state_dict": self.model.state_dict(),

            "optimizer_state_dict": self.optimizer.state_dict(),

            "scaler_state_dict": self.scaler.state_dict(),

            "global_step": self.global_step,

            "current_epoch": self.current_epoch,

            "training_history": self.training_history,

            "training_config": asdict(self.config)

        }

        torch.save(
            checkpoint,
            temporary_path
        )

        os.replace(
            temporary_path,
            path
        )

        print(f"Checkpoint saved: {path}")

        return path

    # ========================================================
    # 7. LOAD CHECKPOINT
    # ========================================================

    def load_checkpoint(self, path):

        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Checkpoint not found: {path}"
            )

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        if "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(
                checkpoint["scaler_state_dict"]
            )

        self.global_step = checkpoint.get(
            "global_step", 0
        )

        self.current_epoch = checkpoint.get(
            "current_epoch", 0
        )

        self.training_history = checkpoint.get(
            "training_history", []
        )

        print("Checkpoint loaded successfully.")

    # ========================================================
    # 8. VALIDATION
    # ========================================================

    def validate(self):

        if self.validation_loader is None:
            print("No validation dataset supplied.")
            return None

        self.model.eval()

        total_loss = 0.0
        total_batches = 0

        with torch.no_grad():

            for batch in self.validation_loader:

                input_ids, labels = self._prepare_batch(
                    batch
                )

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=self.use_amp
                ):

                    logits = self.model(input_ids)

                    loss = self._calculate_loss(
                        logits,
                        labels
                    )

                total_loss += loss.item()
                total_batches += 1

        self.model.train()

        if total_batches == 0:
            return None

        average_loss = total_loss / total_batches

        print(
            f"Validation loss: {average_loss:.6f}"
        )

        return average_loss

    # ========================================================
    # 9. TRAINING STEP
    # ========================================================

    def train_step(self, batch):

        self.model.train()

        input_ids, labels = self._prepare_batch(
            batch
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=self.use_amp
        ):

            logits = self.model(input_ids)

            loss = self._calculate_loss(
                logits,
                labels
            )

        scaled_loss = (
            loss / self.config.gradient_accumulation_steps
        )

        self.scaler.scale(
            scaled_loss
        ).backward()

        return loss.item()

    # ========================================================
    # 10. OPTIMIZER UPDATE
    # ========================================================

    def optimizer_step(self):

        self.scaler.unscale_(
            self.optimizer
        )

        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.max_gradient_norm
        )

        self.scaler.step(
            self.optimizer
        )

        self.scaler.update()

        self.optimizer.zero_grad(
            set_to_none=True
        )

        self.global_step += 1

    # ========================================================
    # 11. MAIN TRAINING LOOP
    # ========================================================

    def train(self):

        print("\nS FOUNDATION MODEL TRAINING")
        print("===========================")

        print(f"Device: {self.device}")
        print(f"Epochs: {self.config.epochs}")
        print(f"Batch size: {self.config.batch_size}")
        print(
            "Mixed precision:",
            self.use_amp
        )

        print("\nTraining started.")

        self.optimizer.zero_grad(
            set_to_none=True
        )

        for epoch in range(
            self.current_epoch,
            self.config.epochs
        ):

            self.current_epoch = epoch

            print(
                f"\nEpoch {epoch + 1}/{self.config.epochs}"
            )

            epoch_loss = 0.0
            batch_count = 0
            pending_batches = 0

            start_time = time.time()

            for batch in self.train_loader:

                loss = self.train_step(batch)

                epoch_loss += loss
                batch_count += 1
                pending_batches += 1

                if (
                    pending_batches
                    >= self.config.gradient_accumulation_steps
                ):

                    self.optimizer_step()
                    pending_batches = 0

                    print(
                        f"Step {self.global_step} | "
                        f"Loss: {loss:.6f}"
                    )

                    if (
                        self.config.validation_interval > 0
                        and self.global_step
                        % self.config.validation_interval == 0
                    ):

                        self.validate()

                    if (
                        self.config.checkpoint_interval > 0
                        and self.global_step
                        % self.config.checkpoint_interval == 0
                    ):

                        self.save_checkpoint()

                if (
                    self.config.max_steps > 0
                    and self.global_step >= self.config.max_steps
                ):
                    break

            # Update for any remaining accumulated batches.
            if pending_batches > 0:
                self.optimizer_step()

            average_loss = (
                epoch_loss / batch_count
                if batch_count > 0
                else None
            )

            elapsed = time.time() - start_time

            epoch_record = {

                "epoch": epoch + 1,

                "average_training_loss": average_loss,

                "global_step": self.global_step,

                "elapsed_seconds": elapsed

            }

            self.training_history.append(
                epoch_record
            )

            print("\nEpoch completed.")

            print(
                f"Average loss: {average_loss}"
            )

            print(
                f"Time: {elapsed:.2f} seconds"
            )

            self.save_checkpoint(
                f"checkpoint_epoch_{epoch + 1}.pt"
            )

            if (
                self.config.max_steps > 0
                and self.global_step >= self.config.max_steps
            ):
                break

        print("\nTraining process completed.")

        return self.training_history

