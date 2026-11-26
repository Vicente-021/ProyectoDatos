"""MinHash clásico para conjuntos de shingles, implementado en Python estándar.

Cada posición aplica una transformación pseudoaleatoria determinista al
fingerprint de cada shingle y conserva el mínimo. Las transformaciones SplitMix64
son permutaciones de 64 bits; su independencia/min-wise es una aproximación
práctica y se valida empíricamente en los experimentos del proyecto.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable, Sequence

if __package__:
    from .sketch import Signature, estimate_jaccard, shingle_fingerprint
else:  # allows: python3 src/minhash.py
    from sketch import Signature, estimate_jaccard, shingle_fingerprint


MASK64 = (1 << 64) - 1
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_MUL1 = 0xBF58476D1CE4E5B9
SPLITMIX_MUL2 = 0x94D049BB133111EB


def _splitmix64(value: int) -> int:
    """A deterministic 64-bit mixing permutation."""
    value = (value + SPLITMIX_GAMMA) & MASK64
    value = ((value ^ (value >> 30)) * SPLITMIX_MUL1) & MASK64
    value = ((value ^ (value >> 27)) * SPLITMIX_MUL2) & MASK64
    return (value ^ (value >> 31)) & MASK64


def _derive_row_parameters(seed: int, num_perm: int) -> tuple[tuple[int, int], ...]:
    """Derive reproducible affine-permutation parameters per signature row."""
    generator = random.Random(seed)
    return tuple(
        (generator.getrandbits(64) | 1, generator.getrandbits(64))
        for _ in range(num_perm)
    )


class MinHash:
    """Create fixed-length MinHash signatures for sets of word shingles.

    Args:
        num_perm: number of signature positions (m).
        seed: integer seed; equal seeds produce the same hash family.
    """

    def __init__(self, num_perm: int = 128, seed: int = 1) -> None:
        if num_perm < 1:
            raise ValueError("num_perm debe ser al menos 1")
        if not isinstance(seed, int):
            raise TypeError("seed debe ser un entero")
        self.num_perm = num_perm
        self.seed = seed
        self._row_parameters = _derive_row_parameters(seed, num_perm)

    def signature(self, shingles: Iterable[Sequence[str]]) -> Signature:
        """Return the minimum hash value in each of the m signature positions."""
        minima = [MASK64] * self.num_perm
        found = False

        for shingle in shingles:
            found = True
            fingerprint = shingle_fingerprint(shingle)
            for row, (multiplier, offset) in enumerate(self._row_parameters):
                affine_value = (fingerprint * multiplier + offset) & MASK64
                value = _splitmix64(affine_value)
                if value < minima[row]:
                    minima[row] = value

        if not found:
            raise ValueError("MinHash no está definido para un conjunto vacío")
        return tuple(minima)
