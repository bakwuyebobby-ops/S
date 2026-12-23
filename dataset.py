
"""
S FOUNDATION MODEL — PHASE 7
DATASET ENGINE

Official context target: 1 billion tokens.
Official vocabulary target: 1,000 tokens.

Supports:
- Streaming text files
- Tokenization
- Training and validation data
- Next-token prediction
- Memory-conscious chunk processing

Does not allocate Phase 7 model weights.
"""

from pathlib import Path
import torch
from torch.utils.data import IterableDataset

from tokenizer import load_tokenizer


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT = "S Foundation Model"
PHASE = 7

VOCAB_SIZE = 1000
MAX_CONTEXT_LENGTH = 1_000_000_000

DEFAULT_SEQUENCE_LENGTH = 2048

DATA_DIRECTORY = Path("data")
TRAIN_DIRECTORY = DATA_DIRECTORY / "train"
VALIDATION_DIRECTORY = DATA_DIRECTORY / "validation"


# ==========================================
# DATA VALIDATION
# ==========================================

def validate_data_files(files):

    if not files:
        raise ValueError("No dataset files supplied.")

    for file in files:

        path = Path(file)

        if not path.exists():
            raise FileNotFoundError(path)

        if not path.is_file():
            raise ValueError(f"Not a file: {path}")

        if path.suffix.lower() not in (".txt", ".text"):
            raise ValueError(
                f"Unsupported dataset format: {path}"
            )

    return True


# ==========================================
# STREAMING DATASET
# ==========================================

class STextDataset(IterableDataset):

    def __init__(
        self,
        files,
        sequence_length=DEFAULT_SEQUENCE_LENGTH,
    ):

        super().__init__()

        self.files = [Path(file) for file in files]
        self.sequence_length = sequence_length

        if sequence_length <= 0:
            raise ValueError("Sequence length must be positive.")

        if sequence_length > MAX_CONTEXT_LENGTH:
            raise ValueError(
                "Sequence exceeds official context limit."
            )

        validate_data_files(self.files)

        self.tokenizer = load_tokenizer()

    def __iter__(self):

        chunk_length = self.sequence_length + 1

        buffer = []

        for file_path in self.files:

            with open(
                file_path,
                "r",
                encoding="utf-8"
            ) as file:

                for line in file:

                    if not line.strip():
                        continue

                    token_ids = self.tokenizer.encode(
                        line
                    ).ids

                    buffer.extend(token_ids)

                    while len(buffer) >= chunk_length:

                        chunk = buffer[:chunk_length]

                        buffer = buffer[chunk_length:]

                        input_ids = torch.tensor(
                            chunk[:-1],
                            dtype=torch.long
                        )

                        target_ids = torch.tensor(
                            chunk[1:],
                            dtype=torch.long
                        )

                        yield {
                            "input_ids": input_ids,
                            "labels": target_ids,
                        }

        # Preserve the final complete chunk only.
        # Do not silently pad incomplete training examples.


# ==========================================
# DATASET LOADER
# ==========================================

def create_dataset(
    files,
    sequence_length=DEFAULT_SEQUENCE_LENGTH,
):

    return STextDataset(
        files=files,
        sequence_length=sequence_length,
    )


# ==========================================
# DIRECTORY DISCOVERY
# ==========================================

def discover_text_files(directory):

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(directory)

    files = sorted(directory.glob("*.txt"))

    if not files:
        raise ValueError(
            f"No .txt files found in {directory}"
        )

    return files


# ==========================================
# TRAINING AND VALIDATION DATA
# ==========================================

def load_training_data(
    sequence_length=DEFAULT_SEQUENCE_LENGTH,
):

    files = discover_text_files(TRAIN_DIRECTORY)

    return create_dataset(
        files,
        sequence_length
    )


def load_validation_data(
    sequence_length=DEFAULT_SEQUENCE_LENGTH,
):

    files = discover_text_files(VALIDATION_DIRECTORY)

    return create_dataset(
        files,
        sequence_length
    )


# ==========================================
# DATASET INFORMATION
# ==========================================

def dataset_information():

    return {
        "project": PROJECT,
        "phase": PHASE,
        "vocabulary_size": VOCAB_SIZE,
        "maximum_context_length": MAX_CONTEXT_LENGTH,
        "default_sequence_length": DEFAULT_SEQUENCE_LENGTH,
        "streaming": True,
        "training_directory": str(TRAIN_DIRECTORY),
        "validation_directory": str(VALIDATION_DIRECTORY),
        "model_weights_allocated": False,
        "training_started": False,
    }


if __name__ == "__main__":

    print("S FOUNDATION MODEL — PHASE 7")
    print("Dataset engine initialized.")

    for key, value in dataset_information().items():
        print(f"{key}: {value}")
