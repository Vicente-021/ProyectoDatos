import unittest

from src.minhash import estimate_jaccard
from src.superminhash import SuperMinHash


class SuperMinHashTests(unittest.TestCase):
    def test_signature_has_requested_length_and_values_in_range(self):
        shingles = {("alpha", "beta"), ("beta", "gamma"), ("gamma", "delta")}
        signature = SuperMinHash(64, seed=13).signature(shingles)

        self.assertEqual(len(signature), 64)
        self.assertTrue(all(0 <= value < 64 for value in signature))

    def test_same_seed_and_set_are_deterministic(self):
        shingles = {("alpha",), ("beta",), ("gamma",)}
        signature_a = SuperMinHash(32, seed=8).signature(shingles)
        signature_b = SuperMinHash(32, seed=8).signature(shingles)
        self.assertEqual(signature_a, signature_b)

    def test_identical_and_disjoint_sets(self):
        sketch = SuperMinHash(64, seed=23)
        set_a = {("alpha",), ("beta",), ("gamma",)}
        set_b = {("alpha",), ("beta",), ("gamma",)}
        set_c = {("delta",), ("epsilon",), ("zeta",)}

        self.assertEqual(
            estimate_jaccard(sketch.signature(set_a), sketch.signature(set_b)),
            1.0,
        )
        self.assertEqual(
            estimate_jaccard(sketch.signature(set_a), sketch.signature(set_c)),
            0.0,
        )

    def test_signature_is_invariant_to_input_order_and_duplicates(self):
        items = [("a",), ("b",), ("c",), ("d",)]
        sketch = SuperMinHash(32, seed=77)
        expected = sketch.signature(items)
        reversed_with_duplicate = sketch.signature(list(reversed(items)) + [("a",)])
        self.assertEqual(expected, reversed_with_duplicate)

    def test_empty_set_is_rejected(self):
        with self.assertRaises(ValueError):
            SuperMinHash().signature([])


if __name__ == "__main__":
    unittest.main()
