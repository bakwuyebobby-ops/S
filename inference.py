
"""
S FOUNDATION MODEL
PHASE 7 — INFERENCE ENGINE

Connects:
- full_model.py
- tokenizer.py
- generate.py
- trained model checkpoints

Inference generates responses without training.
"""

import argparse
import os

import torch

from full_model import create_experimental_model
from generate import (
    TextGenerator,
    GenerationConfig,
    load_generation_checkpoint
)

from tokenizers import Tokenizer


# ============================================================
# 1. INFERENCE ENGINE
# ============================================================

class InferenceEngine:

    def __init__(
        self,
        checkpoint_path,
        tokenizer_path,
        device=None
    ):

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )
        )

        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable.")

        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint missing: {checkpoint_path}"
            )

        if not os.path.isfile(tokenizer_path):
            raise FileNotFoundError(
                f"Tokenizer missing: {tokenizer_path}"
            )

        print("Loading S tokenizer...")

        self.tokenizer = Tokenizer.from_file(
            tokenizer_path
        )

        print("Creating experimental model...")

        self.model = create_experimental_model()

        if (
            self.tokenizer.get_vocab_size()
            > self.model.config.vocabulary_size
        ):
            raise ValueError(
                "Tokenizer vocabulary exceeds model vocabulary."
            )

        print("Loading model checkpoint...")

        self.model = load_generation_checkpoint(
            self.model,
            checkpoint_path,
            device=self.device
        )

        self.model.eval()

        self.generator = TextGenerator(
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device
        )

        print("S inference engine ready.")


    # ========================================================
    # 2. GENERATE RESPONSE
    # ========================================================

    @torch.inference_mode()
    def respond(
        self,
        prompt,
        max_new_tokens=100,
        temperature=0.8,
        top_k=50,
        top_p=0.9,
        do_sample=True,
        seed=None
    ):

        if not isinstance(prompt, str):
            raise TypeError("Prompt must be text.")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
            seed=seed
        )

        generated_ids = self.generator.generate_tokens(
            prompt,
            config
        )

        prompt_encoding = self.tokenizer.encode(prompt)

        # Return only newly generated tokens.
        new_ids = generated_ids[
            len(prompt_encoding.ids):
        ]

        return self.tokenizer.decode(new_ids)


    # ========================================================
    # 3. MODEL INFORMATION
    # ========================================================

    def information(self):

        return {
            "model": "S Foundation Model",
            "mode": "Experimental inference",
            "device": str(self.device),
            "parameters": sum(
                p.numel()
                for p in self.model.parameters()
            ),
            "context_length":
                self.model.config.context_length,
            "vocabulary_size":
                self.model.config.vocabulary_size
        }


    # ========================================================
    # 4. INTERACTIVE CHAT
    # ========================================================

    def chat(self):

        print("\nS FOUNDATION MODEL")
        print("==================")
        print("Type /exit to close.")
        print("Type /info for model information.")

        while True:

            try:
                prompt = input("\nYou: ").strip()

            except (EOFError, KeyboardInterrupt):
                print("\nSession ended.")
                break

            if not prompt:
                continue

            if prompt.lower() == "/exit":
                print("Session ended.")
                break

            if prompt.lower() == "/info":
                print(self.information())
                continue

            try:
                response = self.respond(prompt)
                print("\nS:", response)

            except (ValueError, RuntimeError) as error:
                print("Generation error:", error)


# ============================================================
# 5. COMMAND-LINE ARGUMENTS
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="S Foundation Model inference"
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to compatible model checkpoint"
    )

    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Path to tokenizer JSON file"
    )

    parser.add_argument(
        "--device",
        default=None,
        choices=["cpu", "cuda"]
    )

    parser.add_argument(
        "--prompt",
        default=None
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=100
    )

    args = parser.parse_args()

    engine = InferenceEngine(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        device=args.device
    )

    if args.prompt is not None:

        response = engine.respond(
            args.prompt,
            max_new_tokens=args.max_new_tokens
        )

        print("\nS:", response)

    else:
        engine.chat()


# ============================================================
# 6. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
