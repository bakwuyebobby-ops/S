
"""
S FOUNDATION MODEL
PHASE 7 — TEXT GENERATION ENGINE

Capabilities:
- Greedy decoding
- Temperature sampling
- Top-k sampling
- Top-p sampling
- Token-by-token generation
- Maximum generation length

Requires:
- PyTorch
- full_model.py
- A trained tokenizer
- A compatible trained model checkpoint

IMPORTANT:
A randomly initialized model can generate token IDs,
but its output is not meaningful trained language.
"""

import torch
import torch.nn.functional as F


# ============================================================
# 1. GENERATION CONFIGURATION
# ============================================================

class GenerationConfig:

    def __init__(
        self,
        max_new_tokens=100,
        temperature=1.0,
        top_k=50,
        top_p=0.9,
        do_sample=True,
        repetition_penalty=1.0,
        seed=None
    ):

        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.do_sample = do_sample
        self.repetition_penalty = repetition_penalty
        self.seed = seed

        self.validate()

    def validate(self):

        if self.max_new_tokens < 0:
            raise ValueError(
                "max_new_tokens cannot be negative."
            )

        if self.temperature <= 0:
            raise ValueError(
                "Temperature must be greater than zero."
            )

        if self.top_k < 0:
            raise ValueError(
                "top_k cannot be negative."
            )

        if not 0 < self.top_p <= 1:
            raise ValueError(
                "top_p must be between 0 and 1."
            )

        if self.repetition_penalty <= 0:
            raise ValueError(
                "Repetition penalty must be positive."
            )


# ============================================================
# 2. TEXT GENERATION ENGINE
# ============================================================

class TextGenerator:

    def __init__(
        self,
        model,
        tokenizer,
        device=None
    ):

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )
        )

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        self.model = model.to(self.device)

        self.tokenizer = tokenizer

        self.model.eval()

        self.context_length = (
            self.model.config.context_length
        )

        self.vocabulary_size = (
            self.model.config.vocabulary_size
        )

    # ========================================================
    # 3. TOKENIZE PROMPT
    # ========================================================

    def encode_prompt(self, prompt):

        if not isinstance(prompt, str):
            raise TypeError("Prompt must be text.")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        token_ids = self.tokenizer.encode(prompt)

        if hasattr(token_ids, "ids"):
            token_ids = token_ids.ids

        if not token_ids:
            raise ValueError(
                "Tokenizer returned no tokens."
            )

        if min(token_ids) < 0:
            raise ValueError("Invalid token ID.")

        if max(token_ids) >= self.vocabulary_size:
            raise ValueError(
                "Tokenizer vocabulary does not match model."
            )

        return token_ids

    # ========================================================
    # 4. REPETITION PENALTY
    # ========================================================

    def apply_repetition_penalty(
        self,
        logits,
        generated_ids,
        penalty
    ):

        if penalty == 1.0:
            return logits

        for token_id in set(generated_ids):

            if token_id < 0 or token_id >= logits.size(-1):
                continue

            if logits[0, token_id] < 0:

                logits[0, token_id] *= penalty

            else:

                logits[0, token_id] /= penalty

        return logits

    # ========================================================
    # 5. TOP-K FILTERING
    # ========================================================

    def apply_top_k(self, logits, top_k):

        if top_k <= 0:
            return logits

        top_k = min(
            top_k,
            logits.size(-1)
        )

        threshold = torch.topk(
            logits,
            top_k,
            dim=-1
        ).values[:, -1:]

        return logits.masked_fill(
            logits < threshold,
            float("-inf")
        )

    # ========================================================
    # 6. TOP-P FILTERING
    # ========================================================

    def apply_top_p(self, logits, top_p):

        if top_p >= 1.0:
            return logits

        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True,
            dim=-1
        )

        probabilities = F.softmax(
            sorted_logits,
            dim=-1
        )

        cumulative_probabilities = torch.cumsum(
            probabilities,
            dim=-1
        )

        remove_tokens = (
            cumulative_probabilities > top_p
        )

        # Keep the first token that crosses the threshold.
        remove_tokens[..., 1:] = (
            remove_tokens[..., :-1].clone()
        )

        remove_tokens[..., 0] = False

        indices_to_remove = torch.zeros_like(
            remove_tokens
        )

        indices_to_remove.scatter_(
            dim=-1,
            index=sorted_indices,
            src=remove_tokens
        )

        return logits.masked_fill(
            indices_to_remove,
            float("-inf")
        )

    # ========================================================
    # 7. SELECT NEXT TOKEN
    # ========================================================

    def select_next_token(
        self,
        logits,
        config,
        generated_ids
    ):

        logits = self.apply_repetition_penalty(
            logits,
            generated_ids,
            config.repetition_penalty
        )

        if not config.do_sample:

            return torch.argmax(
                logits,
                dim=-1,
                keepdim=True
            )

        logits = logits / config.temperature

        logits = self.apply_top_k(
            logits,
            config.top_k
        )

        logits = self.apply_top_p(
            logits,
            config.top_p
        )

        probabilities = F.softmax(
            logits,
            dim=-1
        )

        if not torch.isfinite(probabilities).all():
            raise RuntimeError(
                "Invalid token probabilities."
            )

        return torch.multinomial(
            probabilities,
            num_samples=1
        )

    # ========================================================
    # 8. GENERATE TOKENS
    # ========================================================

    @torch.inference_mode()
    def generate_tokens(
        self,
        prompt,
        config=None
    ):

        config = config or GenerationConfig()

        if config.seed is not None:

            generator = torch.Generator(
                device=self.device
            )

            generator.manual_seed(
                config.seed
            )

        else:

            generator = None

        prompt_ids = self.encode_prompt(prompt)

        if len(prompt_ids) > self.context_length:
            raise ValueError(
                "Prompt exceeds model context length."
            )

        input_ids = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=self.device
        )

        generated_ids = list(prompt_ids)

        for _ in range(config.max_new_tokens):

            # Keep the most recent context tokens.
            context_ids = input_ids[
                :, -self.context_length:
            ]

            logits = self.model(
                context_ids
            )

            next_token_logits = logits[:, -1, :].clone()

            next_token = self.select_next_token(
                next_token_logits,
                config,
                generated_ids
            ) if generator is None else self._select_with_generator(
                next_token_logits,
                config,
                generated_ids,
                generator
            )

            token_id = next_token.item()

            generated_ids.append(token_id)

            input_ids = torch.cat(
                [
                    input_ids,
                    next_token
                ],
                dim=1
            )

        return generated_ids

    # ========================================================
    # 9. GENERATOR-AWARE TOKEN SELECTION
    # ========================================================

    def _select_with_generator(
        self,
        logits,
        config,
        generated_ids,
        generator
    ):

        logits = self.apply_repetition_penalty(
            logits,
            generated_ids,
            config.repetition_penalty
        )

        if not config.do_sample:

            return torch.argmax(
                logits,
                dim=-1,
                keepdim=True
            )

        logits = logits / config.temperature

        logits = self.apply_top_k(
            logits,
            config.top_k
        )

        logits = self.apply_top_p(
            logits,
            config.top_p
        )

        probabilities = F.softmax(
            logits,
            dim=-1
        )

        return torch.multinomial(
            probabilities,
            num_samples=1,
            generator=generator
        )

    # ========================================================
    # 10. GENERATE TEXT
    # ========================================================

    def generate(
        self,
        prompt,
        config=None
    ):

        generated_ids = self.generate_tokens(
            prompt,
            config
        )

        text = self.tokenizer.decode(
            generated_ids
        )

        return text


# ============================================================
# 11. CHECKPOINT LOADING
# ============================================================

def load_generation_checkpoint(
    model,
    checkpoint_path,
    device=None
):

    import os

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
    model.eval()

    print("Generation checkpoint loaded.")

    return model


# ============================================================
# 12. DEVELOPMENT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    print("S FOUNDATION MODEL")
    print("Text generation engine is ready.")

    print("\nAvailable generation methods:")

    print("- Greedy decoding")
    print("- Temperature sampling")
    print("- Top-k sampling")
    print("- Top-p sampling")
    print("- Repetition penalty")

    print(
        "\nConnect a trained model and tokenizer "
        "before generating meaningful text."
    )

    print("\nNo generation or training was started.")
