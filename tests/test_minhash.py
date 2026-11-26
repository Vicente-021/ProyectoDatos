import unittest

from src.minhash import MinHash, estimate_jaccard
from src.validate_minhash import make_set_pair, validate_minhash


class MinHashTests(unittest.TestCase):
    def test_signature_is_deterministic_for_same_seed(self):
        shingles = {("alpha", "beta"), ("beta", "gamma"), ("gamma", "delta")}
        self.assertEqual(MinHash(32, seed=17).signature(shingles), MinHash(32, seed=17).signature(shingles))

    def test_identical_and_disjoint_sets(self):
        minhash = MinHash(64, seed=9)
        set_a = {("alpha",), ("beta",), ("gamma",)}
        set_b = {("alpha",), ("beta",), ("gamma",)}
        set_c = {("delta",), ("epsilon",), ("zeta",)}
        signature_a = minhash.signature(set_a)
        signature_b = minhash.signature(set_b)
        signature_c = minhash.signature(set_c)

        self.assertEqual(estimate_jaccard(signature_a, signature_b), 1.0)
        self.assertEqual(estimate_jaccard(signature_a, signature_c), 0.0)

    def test_estimate_is_reasonable_on_small_known_example(self):
        minhash = MinHash(512, seed=2026)
        set_a = {("a",), ("b",), ("c",)}
        set_b = {("a",), ("b",), ("d",)}
        estimate = estimate_jaccard(minhash.signature(set_a), minhash.signature(set_b))

        # Exact Jaccard is 2/4 = 0.5; a finite sketch is an approximation.
        self.assertLess(abs(estimate - 0.5), 0.1)

    def test_empty_inputs_and_incompatible_signatures_raise(self):
        with self.assertRaises(ValueError):
            MinHash().signature(set())
        with self.assertRaises(ValueError):
            estimate_jaccard((1, 2), (1,))
        with self.assertRaises(ValueError):
            estimate_jaccard((), ())

    def test_synthetic_validation_builds_known_jaccard_sets(self):
        set_a, set_b, exact = make_set_pair(20, "0.5")
        self.assertEqual(len(set_a | set_b), 20)
        self.assertEqual(exact, 0.5)

        rows = validate_minhash(
            trials=10,
            union_sizes=(20,),
            target_jaccards=("0.5",),
            signature_sizes=(8,),
            seed=4,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["exact_jaccard"], 0.5)
        self.assertGreaterEqual(rows[0]["variance"], 0)


if __name__ == "__main__":
    unittest.main()
