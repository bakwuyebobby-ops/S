
"""
S FOUNDATION MODEL — PHASE 7
Independent architecture and parameter-count tests.

Run:
python -m unittest test_model.py -v

These tests do not allocate model weights or start training.
"""

import unittest

from model import (
    CONFIG,
    TARGET_PARAMETERS,
    Phase7Config,
    validate_config,
    calculate_parameters,
    validate_parameter_count,
    storage_estimates,
)


class TestPhase7Configuration(unittest.TestCase):

    def test_hidden_width(self):
        self.assertEqual(CONFIG.hidden_width, 1_000_000)

    def test_attention_heads(self):
        self.assertEqual(CONFIG.attention_heads, 1_000)

    def test_transformer_layers(self):
        self.assertEqual(CONFIG.transformer_layers, 1_000)

    def test_context_length(self):
        self.assertEqual(CONFIG.context_length, 1_000_000_000)

    def test_feedforward_width(self):
        self.assertEqual(CONFIG.feedforward_width, 1_000_000_000)

    def test_vocabulary_size(self):
        self.assertEqual(CONFIG.vocab_size, 1_000)

    def test_head_dimension(self):
        self.assertEqual(CONFIG.head_dimension, 1_000)

    def test_activation(self):
        self.assertEqual(CONFIG.activation, "GELU")

    def test_learned_positions(self):
        self.assertEqual(CONFIG.positional_encoding, "Learned")


class TestPhase7Architecture(unittest.TestCase):

    def test_configuration_is_valid(self):
        self.assertTrue(validate_config())

    def test_attention_dimensions_match(self):
        self.assertEqual(
            CONFIG.hidden_width,
            CONFIG.attention_heads * CONFIG.head_dimension
        )

    def test_configuration_is_immutable(self):
        with self.assertRaises(AttributeError):
            CONFIG.hidden_width = 512

    def test_parameter_count(self):
        report = calculate_parameters()

        self.assertEqual(
            report["total_parameters"],
            TARGET_PARAMETERS
        )

    def test_parameter_count_validation(self):
        report = validate_parameter_count()

        self.assertEqual(
            report["total_parameters"],
            2_005_001_011_002_000_000
        )

    def test_attention_parameter_breakdown(self):
        report = calculate_parameters()

        self.assertEqual(
            report["attention_weights"],
            4_000_000_000_000_000
        )

    def test_feedforward_parameter_breakdown(self):
        report = calculate_parameters()

        self.assertEqual(
            report["feedforward_weights"],
            2_000_000_000_000_000_000
        )

    def test_positional_embedding_count(self):
        report = calculate_parameters()

        self.assertEqual(
            report["positional_embeddings"],
            1_000_000_000_000_000
        )

    def test_fp16_storage_estimate(self):
        storage = storage_estimates(TARGET_PARAMETERS)

        self.assertEqual(
            storage["FP16_bytes"],
            TARGET_PARAMETERS * 2
        )

    def test_fp32_storage_estimate(self):
        storage = storage_estimates(TARGET_PARAMETERS)

        self.assertEqual(
            storage["FP32_bytes"],
            TARGET_PARAMETERS * 4
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
