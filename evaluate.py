
"""
S FOUNDATION MODEL
PHASE 7 — EVALUATION ENGINE

Measures model performance using validation data.

Metrics:
- Validation loss
- Perplexity
- Token accuracy
- Evaluated tokens
- Evaluated batches

This file does not train the model.
"""

import os
import json
import math
from datetime import datetime, timezone

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ============================================================
# 1. EVALUATION CONFIGURATION
# ============================================================

class EvaluationConfig:

    def __init__(
        self,
        batch_size=1,
        num_workers=0,
        ignore_index=-100,
        report_directory="evaluation_reports"
    ):

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.ignore_index = ignore_index
        self.report_directory = report_directory


# ============================================================
# 2. EVALUATION ENGINE
# ============================================================

class EvaluationEngine:

    def __init__(
        self,
        model,
        validation_dataset,
        config=None,
        device=None
    ):

        self.config = config or EvaluationConfig()

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )
        )

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        self.model = model.to(self.device)

        self.validation_dataset = validation_dataset

        if isinstance(validation_dataset, DataLoader):
            self.validation_loader = validation_dataset
        else:
            self.validation_loader = DataLoader(
                validation_dataset,
                batch_size=self.config.batch_size,
                num_workers=self.config.num_workers,
                pin_memory=self.device.type == "cuda"
            )

        os.makedirs(
            self.config.report_directory,
            exist_ok=True
        )

    # ========================================================
    # 3. PREPARE VALIDATION BATCH
    # ========================================================

    def prepare_batch(self, batch):

        if not isinstance(batch, dict):
            raise TypeError(
                "Validation batch must be a dictionary."
            )

        if "input_ids" not in batch:
            raise KeyError("Missing input_ids.")

        if "labels" not in batch:
            raise KeyError("Missing labels.")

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
    # 4. CALCULATE METRICS
    # ========================================================

    def calculate_metrics(
        self,
        logits,
        labels
    ):

        vocabulary_size = logits.shape[-1]

        losses = F.cross_entropy(
            logits.reshape(-1, vocabulary_size),
            labels.reshape(-1),
            ignore_index=self.config.ignore_index,
            reduction="sum"
        )

        predictions = logits.argmax(dim=-1)

        valid_mask = (
            labels != self.config.ignore_index
        )

        correct = (
            (predictions == labels) & valid_mask
        ).sum().item()

        token_count = valid_mask.sum().item()

        return {
            "total_loss": losses.item(),
            "correct_tokens": correct,
            "token_count": token_count
        }

    # ========================================================
    # 5. RUN EVALUATION
    # ========================================================

    def evaluate(self):

        print("\nS FOUNDATION MODEL EVALUATION")
        print("=============================")

        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_tokens = 0
        total_batches = 0

        with torch.inference_mode():

            for batch in self.validation_loader:

                input_ids, labels = self.prepare_batch(
                    batch
                )

                logits = self.model(input_ids)

                metrics = self.calculate_metrics(
                    logits,
                    labels
                )

                total_loss += metrics["total_loss"]

                total_correct += metrics["correct_tokens"]

                total_tokens += metrics["token_count"]

                total_batches += 1

                print(
                    f"Batch {total_batches} evaluated."
                )

        if total_tokens == 0:
            raise ValueError(
                "No valid tokens were found in the validation dataset."
            )

        average_loss = total_loss / total_tokens

        # Prevent numerical overflow.
        perplexity = math.exp(
            min(average_loss, 100)
        )

        accuracy = (
            total_correct / total_tokens
        )

        results = {

            "model": "S Foundation Model",

            "evaluation_time": datetime.now(
                timezone.utc
            ).isoformat(),

            "validation_loss": average_loss,

            "perplexity": perplexity,

            "token_accuracy": accuracy,

            "token_accuracy_percentage": accuracy * 100,

            "correct_tokens": total_correct,

            "evaluated_tokens": total_tokens,

            "evaluated_batches": total_batches

        }

        self.print_results(results)

        self.save_report(results)

        return results

    # ========================================================
    # 6. DISPLAY RESULTS
    # ========================================================

    def print_results(self, results):

        print("\nEVALUATION RESULTS")
        print("------------------")

        print(
            f"Validation loss: "
            f"{results['validation_loss']:.6f}"
        )

        print(
            f"Perplexity: "
            f"{results['perplexity']:.6f}"
        )

        print(
            f"Token accuracy: "
            f"{results['token_accuracy_percentage']:.2f}%"
        )

        print(
            f"Evaluated tokens: "
            f"{results['evaluated_tokens']}"
        )

        print(
            f"Evaluated batches: "
            f"{results['evaluated_batches']}"
        )

    # ========================================================
    # 7. SAVE EVALUATION REPORT
    # ========================================================

    def save_report(self, results):

        filename = (
            "evaluation_"
            + datetime.now(timezone.utc).strftime(
                "%Y%m%d_%H%M%S"
            )
            + ".json"
        )

        path = os.path.join(
            self.config.report_directory,
            filename
        )

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                results,
                file,
                indent=4
            )

        print(
            f"\nEvaluation report saved: {path}"
        )

        return path


# ============================================================
# 8. CHECKPOINT LOADING
# ============================================================

def load_model_checkpoint(
    model,
    checkpoint_path,
    device=None
):

    device = torch.device(
        device or (
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )
    )

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)

    print("Model checkpoint loaded.")

    return model


# ============================================================
# 9. MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":

    print("S FOUNDATION MODEL")
    print("Evaluation module is ready.")

    print(
        "\nTo evaluate S, connect:"
        "\n1. A model"
        "\n2. A validation dataset"
        "\n3. An optional checkpoint"
    )

    print(
        "\nNo training or evaluation was started."
    )
