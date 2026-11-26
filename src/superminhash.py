"""SuperMinHash Algorithm 4 from Ertl (2017), in Python."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence

if __package__:
    from .sketch import Signature, element_seed, shingle_fingerprint
else:  # allows: python3 src/superminhash.py
    from sketch import Signature, element_seed, shingle_fingerprint


class SuperMinHash:
    """Build a SuperMinHash signature using lazy permutation initialization and early exit.

    The public interface matches MinHash: ``signature(shingles)`` returns a tuple
    with ``num_perm`` values. Each element seeds its own deterministic PRNG stream,
    so the same shingle generates the same random sequence in every set.
    """

    def __init__(self, num_perm: int = 128, seed: int = 1) -> None:
        if num_perm < 1:
            raise ValueError("num_perm debe ser al menos 1")
        if not isinstance(seed, int):
            raise TypeError("seed debe ser un entero")
        self.num_perm = num_perm
        self.seed = seed

    def signature(self, shingles: Iterable[Sequence[str]]) -> Signature:
        m = self.num_perm
        minima = [math.inf] * m

        # p is a lazily initialized partial Fisher-Yates permutation.
        permutation = [0] * m
        initialized_for = [-1] * m

        # Histogram of floor(minima[j]); the last bin also represents +inf.
        histogram = [0] * m
        histogram[m - 1] = m
        highest_nonempty_bin = m - 1

        found = False
        for element_index, shingle in enumerate(shingles):
            found = True
            fingerprint = shingle_fingerprint(shingle)
            rng = random.Random(element_seed(fingerprint, self.seed, "superminhash-v1"))

            j = 0
            while j <= highest_nonempty_bin:
                random_fraction = rng.random()
                k = rng.randrange(j, m)

                if initialized_for[j] != element_index:
                    initialized_for[j] = element_index
                    permutation[j] = j
                if initialized_for[k] != element_index:
                    initialized_for[k] = element_index
                    permutation[k] = k

                permutation[j], permutation[k] = permutation[k], permutation[j]
                signature_position = permutation[j]
                candidate = random_fraction + j

                if candidate < minima[signature_position]:
                    previous_value = minima[signature_position]
                    previous_bin = (
                        m - 1
                        if math.isinf(previous_value) or previous_value >= m - 1
                        else int(previous_value)
                    )
                    minima[signature_position] = candidate

                    # The new value lies in [j, j+1), so its bin is j.
                    if j < previous_bin:
                        histogram[previous_bin] -= 1
                        histogram[j] += 1
                        while (
                            highest_nonempty_bin > 0
                            and histogram[highest_nonempty_bin] == 0
                        ):
                            highest_nonempty_bin -= 1

                j += 1

        if not found:
            raise ValueError("SuperMinHash no está definido para un conjunto vacío")
        return tuple(minima)
