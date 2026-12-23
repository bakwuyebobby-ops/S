
"""
S FOUNDATION MODEL — PHASE 7
TOKENIZER

Official specifications:
Vocabulary size: 1,000
Maximum context length: 1,000,000,000 tokens

The tokenizer converts text into token IDs.
It does not allocate model weights.

Long documents are processed incrementally in chunks.
"""

from pathlib import Path
from tokenizers import Tokenizer, models, trainers
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


# ==========================================
# PHASE 7 SPECIFICATIONS
# ==========================================

PROJECT_NAME = "S Foundation Model"
PHASE = 7

VOCAB_SIZE = 1_000
MAX_CONTEXT_TOKENS = 1_000_000_000

TOKENIZER_TYPE = "Byte-Level BPE"

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",
]

TOKENIZER_DIRECTORY = Path("phase7_tokenizer")
TOKENIZER_FILE = TOKENIZER_DIRECTORY / "tokenizer.json"


# ==========================================
# TOKENIZER CREATION
# ==========================================

def create_tokenizer():

    tokenizer = Tokenizer(
        models.BPE(unk_token="[UNK]")
    )

    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=False
    )

    tokenizer.decoder = ByteLevelDecoder()

    return tokenizer


# ==========================================
# TOKENIZER TRAINING
# ==========================================

def train_tokenizer(training_files):

    if not training_files:
        raise ValueError("No training files supplied.")

    for file in training_files:
        if not Path(file).is_file():
            raise FileNotFoundError(file)

    tokenizer = create_tokenizer()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train(
        files=[str(file) for file in training_files],
        trainer=trainer,
    )

    if tokenizer.get_vocab_size() != VOCAB_SIZE:
        raise ValueError(
            "Tokenizer vocabulary does not equal 1,000. "
            f"Actual size: {tokenizer.get_vocab_size()}"
        )

    TOKENIZER_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    tokenizer.save(str(TOKENIZER_FILE))

    print("Tokenizer training completed.")
    print("Vocabulary:", tokenizer.get_vocab_size())
    print("Saved:", TOKENIZER_FILE)

    return tokenizer


# ==========================================
# LOAD TOKENIZER
# ==========================================

def load_tokenizer():

    if not TOKENIZER_FILE.exists():
        raise FileNotFoundError(
            "Tokenizer not found. Train it first."
        )

    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_FILE)
    )

    if tokenizer.get_vocab_size() != VOCAB_SIZE:
        raise ValueError("Incorrect tokenizer vocabulary size.")

    return tokenizer


# ==========================================
# TEXT ENCODING
# ==========================================

def encode_text(text, tokenizer):

    if not isinstance(text, str):
        raise TypeError("Input must be text.")

    return tokenizer.encode(text).ids


# ==========================================
# TEXT DECODING
# ==========================================

def decode_tokens(token_ids, tokenizer):

    return tokenizer.decode(token_ids)


# ==========================================
# STREAMING TOKEN CHUNKS
# ==========================================

def stream_file_tokens(
    file_path,
    tokenizer,
    chunk_size=2048,
):
    """
    Read a document incrementally.

    Yields manageable token chunks instead of
    keeping an entire large document in memory.

    chunk_size is a development setting, not
    the official Phase 7 context length.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    buffer = []

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:

            token_ids = encode_text(line, tokenizer)

            buffer.extend(token_ids)

            while len(buffer) >= chunk_size:

                yield buffer[:chunk_size]

                buffer = buffer[chunk_size:]

    if buffer:
        yield buffer


# ==========================================
# SPECIFICATION REPORT
# ==========================================

def get_tokenizer_report(tokenizer):

    return {
        "project": PROJECT_NAME,
        "phase": PHASE,
        "tokenizer_type": TOKENIZER_TYPE,
        "vocabulary_size": tokenizer.get_vocab_size(),
        "target_vocabulary_size": VOCAB_SIZE,
        "maximum_context_tokens": MAX_CONTEXT_TOKENS,
        "vocabulary_valid": (
            tokenizer.get_vocab_size() == VOCAB_SIZE
        ),
        "streaming_supported": True,
        "full_model_weights_allocated": False,
        "training_started": False,
    }


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("S FOUNDATION MODEL — PHASE 7")
    print("Tokenizer module loaded.")

    print("Vocabulary target:", VOCAB_SIZE)
    print("Maximum context:", MAX_CONTEXT_TOKENS)
    print("Tokenizer:", TOKENIZER_TYPE)

    print("Model weights allocated: NO")
    print("Model training started: NO")

    if TOKENIZER_FILE.exists():

        tokenizer = load_tokenizer()

        report = get_tokenizer_report(tokenizer)

        print("Tokenizer status: LOADED")
        print("Vocabulary:", report["vocabulary_size"])

    else:

        print("Tokenizer status: NOT TRAINED")
        print(
            "Add a training corpus before training "
            "the tokenizer."
        )
