"""
S FOUNDATION MODEL — PHASE 7
train.py

Exact target architecture:
    Parameters:         2,005,001,011,002,000,000
    Hidden width:       1,000,000
    Attention heads:    1,000
    Transformer layers: 1,000
    Context length:     1,000,000,000
    Feedforward width:  1,000,000,000
    Vocabulary size:    1,000

This script performs specification validation.
It does NOT allocate the model's full weights or claim training.
"""

import argparse
import json
import sys
from pathlib import Path
from types import MappingProxyType

# --------------------------------------------------
# PHASE 7 — IMMUTABLE ARCHITECTURE SPECIFICATION
# --------------------------------------------------

CONFIG = MappingProxyType({
    "hidden_width": 1_000_000,
    "attention_heads": 1_000,
    "transformer_layers": 1_000,
    "context_length": 1_000_000_000,
    "feedforward_width": 1_000_000_000,
    "vocabulary_size": 1_000,
    "head_dimension": 1_000,
    "activation": "GELU",
    "attention": "Dense Multi-Head Self-Attention",
    "position_embedding": "Learned",
    "dropout": 0.0,
    "output_projection": "Untied, bias-free",
})

TARGET_PARAMETERS = 2_005_001_011_002_000_000

CHECKPOINT_DIR = Path("checkpoints/phase7")
REPORT_PATH = Path("phase7_validation.json")


# --------------------------------------------------
# PARAMETER CALCULATOR
# --------------------------------------------------

def calculate_parameters(config):
    d = config["hidden_width"]
    f = config["feedforward_width"]
    layers = config["transformer_layers"]
    context = config["context_length"]
    vocab = config["vocabulary_size"]

    # Per transformer layer:
    # Attention weights (Q, K, V, O): 4*d*d
    # Feed-forward weights (up + down): 2*d*f
    # Feed-forward first-layer bias: f
    # Layer normalization parameters (2 norms * gamma/beta): 4*d
    # Attention projection biases (Q, K, V, O): 4*d
    # Feed-forward output projection bias: 1*d
    # Total remaining layer terms: 4*d + 4*d + d = 9*d

    per_layer = (
        4 * d * d
        + 2 * d * f
        + f
        + 9 * d
    )

    token_embeddings = vocab * d
    position_embeddings = context * d
    output_projection = d * vocab
    final_layer_norm = 2 * d

    total = (
        layers * per_layer
        + token_embeddings
        + position_embeddings
        + output_projection
        + final_layer_norm
    )

    return {
        "attention_weights": layers * 4 * d * d,
        "feedforward_weights": layers * 2 * d * f,
        "feedforward_biases": layers * f,
        "other_layer_parameters": layers * 9 * d,
        "token_embeddings": token_embeddings,
        "position_embeddings": position_embeddings,
        "output_projection": output_projection,
        "final_layer_norm": final_layer_norm,
        "total": total,
    }


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate_architecture(config=CONFIG):
    int_fields = (
        "hidden_width",
        "attention_heads",
        "transformer_layers",
        "context_length",
        "feedforward_width",
        "vocabulary_size",
        "head_dimension",
    )
    for field in int_fields:
        value = config[field]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{field} must be a positive integer, got {value!r}.")

    if config["hidden_width"] % config["attention_heads"] != 0:
        raise ValueError("Hidden width must divide evenly across heads.")

    if config["hidden_width"] // config["attention_heads"] != config["head_dimension"]:
        raise ValueError("Head dimension mismatch.")

    if config["dropout"] != 0.0:
        raise ValueError(f"Expected dropout 0.0, got {config['dropout']!r}.")

    counts = calculate_parameters(config)

    if counts["total"] != TARGET_PARAMETERS:
        raise RuntimeError(
            "Phase 7 parameter count mismatch!\n"
            f"Expected: {TARGET_PARAMETERS}\n"
            f"Calculated: {counts['total']}"
        )

    return counts


# --------------------------------------------------
# MEMORY ESTIMATION
# --------------------------------------------------

def estimate_storage(parameter_count):
    fp16_bytes = parameter_count * 2
    fp32_bytes = parameter_count * 4
    # Rough lower bound for mixed-precision AdamW (FP16 weights + grads + FP32 master/moments)
    adamw_mixed_precision_bytes = parameter_count * 16

    return {
        "fp16_bytes": fp16_bytes,
        "fp16_decimal_exabytes": fp16_bytes / 10**18,
        "fp32_bytes": fp32_bytes,
        "fp32_decimal_exabytes": fp32_bytes / 10**18,
        "adamw_mixed_precision_bytes": adamw_mixed_precision_bytes,
        "adamw_mixed_precision_decimal_exabytes": adamw_mixed_precision_bytes / 10**18,
    }


# --------------------------------------------------
# SAFE TRAINING GATE
# --------------------------------------------------

def training_gate():
    """
    Full Phase 7 training is intentionally disabled.

    No ordinary phone or free notebook can provide the
    resources needed for this architecture.
    """

    return {
        "training_allowed": False,
        "reason": (
            "Full Phase 7 training requires an independently "
            "verified distributed hardware and memory plan."
        ),
        "weights_allocated": False,
        "training_started": False,
    }


# --------------------------------------------------
# REPORT
# --------------------------------------------------

def save_report(counts, storage, gate, report_path=REPORT_PATH):
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "project": "S Foundation Model",
        "phase": 7,
        "architecture": dict(CONFIG),
        "target_parameters": TARGET_PARAMETERS,
        "calculated_parameters": counts["total"],
        "parameter_count_verified": counts["total"] == TARGET_PARAMETERS,
        "parameter_breakdown": counts,
        "storage_estimates": storage,
        "training_status": "NOT_STARTED",
        "weights_allocated": False,
        "checkpoint_created": False,
        "checkpoint_directory": str(CHECKPOINT_DIR),
        "training_gate": gate,
    }

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    return report


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="S Phase 7 validation and training gate"
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate architecture without allocating weights.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=REPORT_PATH,
        help=f"Path to write the JSON validation report (default: {REPORT_PATH}).",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("S FOUNDATION MODEL — PHASE 7")
    print("=" * 60)

    try:
        counts = validate_architecture()
    except (ValueError, RuntimeError) as exc:
        print(f"\nArchitecture validation: FAILED\n{exc}", file=sys.stderr)
        sys.exit(1)

    storage = estimate_storage(counts["total"])
    gate = training_gate()

    print("\nArchitecture validation: PASSED")
    print("Parameter count:", f"{counts['total']:,}")

    print(
        "FP16 weight storage:",
        f"{storage['fp16_decimal_exabytes']:.6f} EB",
    )
    print(
        "FP32 weight storage:",
        f"{storage['fp32_decimal_exabytes']:.6f} EB",
    )
    print(
        "Est. mixed-precision AdamW memory:",
        f"{storage['adamw_mixed_precision_decimal_exabytes']:.6f} EB",
    )

    print("\nTraining status: NOT STARTED")
    print("Weights allocated: NO")
    print("Full training permitted:", gate["training_allowed"])
    print("\nReason:", gate["reason"])

    save_report(counts, storage, gate, report_path=args.report_path)

    print("\nValidation report saved to:", args.report_path)

    if not args.validate_only:
        print(
            "\nNo training was started. "
            "The Phase 7 training gate remains closed."
        )


if __name__ == "__main__":
    main()
