
"""
S FOUNDATION MODEL — PHASE 7
Independent parameter calculator verification tests.

Run:
python -m unittest test_parameter_calculator.py -v

This file independently recalculates the parameter count
and compares it with model.py.

No model weights are allocated.
No training is started.
"""

import unittest

from model import CONFIG, calculate_parameters, TARGET_PARAMETERS


EXPECTED_TOTAL = 2_005_001_011_002_000_000


def independent_parameter_calculation(config):
    """Calculate parameters independently of model.py."""

    d = config.hidden_width
    f = config.feedforward_width
    layers = config.transformer_layers

    breakdown = {
        "attention_weights": 4 * d * d * layers,
        "feedforward_weights": 2 * d * f * layers,
        "feedforward_bias": f * layers,
        "other_layer_terms": 9 * d * layers,
        "token_embeddings": config.vocab_size * d,
        "positional_embeddings": config.context_length * d,
        "output_projection": d * config.vocab_size,
        "final_layer_norm": 2 * d,
    }

    breakdown["total_parameters"] = sum(breakdown.values())

    return breakdown


class TestIndependentParameterCalculator(unittest.TestCase):

    def test_independent_total(self):
        result = independent_parameter_calculation(CONFIG)

        self.assertEqual(
            result["total_parameters"],
            EXPECTED_TOTAL
        )

    def test_matches_model_calculator(self):
        independent = independent_parameter_calculation(CONFIG)
        model_result = calculate_parameters(CONFIG)

        self.assertEqual(
            independent,
            model_result
        )

    def test_attention_weights(self):
        result = independent_parameter_calculation(CONFIG)

        self.assertEqual(
            result["attention_weights"],
            4_000_000_000_000_000
        )

    def test_feedforward_weights(self):
        result = independent_parameter_calculation(CONFIG)

        self.assertEqual(
            result["feedforward_weights"],
            2_000_000_000_000_000_000
        )

    def test_feedforward_bias(self):
        result = independent_parameter_calculation(CONFIG)

        self.assertEqual(
            result["feedforward_bias"],
            1_000_000_000_000
        )

    def test_other_layer_terms(self):
        result = independent_parameter_calculation(CONFIG)

        self.assertEqual(
            result["other_layer_terms"],
            9_000_000_000
        )

    def test_token_embeddings(self):
        result = independent_parameter_calculation(CONFIG)

        self.assertEqual(
            result["token_embeddings"],
            1_000_000_000
        )

    def test_positional_embeddings(self):
        result = independent_parameter_calculation(CONFIG)

        self.assertEqual(
            result["positional_embeddings"],
            1_000_000_000_000_000
        )

    def test_output_projection(self):
        result = independent_parameter_calculation(CONFIG)

        self.assertEqual(
            result["output_projection"],
            1_000_000_000
        )

    def test_final_layer_norm(self):
        result = independent_parameter_calculation(CONFIG)

        self.assertEqual(
            result["final_layer_norm"],
            2_000_000
        )

    def test_target_constant(self):
        self.assertEqual(
            TARGET_PARAMETERS,
            EXPECTED_TOTAL
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
