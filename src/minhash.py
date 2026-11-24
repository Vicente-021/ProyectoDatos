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


def _shingle_fingerprint(shingle: Sequence[str]) -> int:
    """Stable 64-bit fingerprint; NUL separators are safe for word tokens."""
    encoded = "\0".join(shingle).encode("utf-8")
    digest = hashlib.blake2b(
        encoded,
        digest_size=8,
        person=b"doc-minhash-v1",
    ).digest()
    return int.from_bytes(digest, byteorder="big")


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

    def signature(self, shingles: Iterable[Sequence[str]]) -> tuple[int, ...]:
        """Return the minimum hash value in each of the m signature positions."""
        minima = [MASK64] * self.num_perm
        found = False

        for shingle in shingles:
            found = True
            fingerprint = _shingle_fingerprint(shingle)
            for row, (multiplier, offset) in enumerate(self._row_parameters):
                affine_value = (fingerprint * multiplier + offset) & MASK64
                value = _splitmix64(affine_value)
                if value < minima[row]:
                    minima[row] = value

        if not found:
            raise ValueError("MinHash no está definido para un conjunto vacío")
        return tuple(minima)


def estimate_jaccard(
    signature_a: Sequence[int], signature_b: Sequence[int]
) -> float:
    """Estimate Jaccard as the fraction of matching signature positions."""
    if len(signature_a) != len(signature_b):
        raise ValueError("Las firmas deben tener el mismo tamaño")
    if not signature_a:
        raise ValueError("Las firmas no pueden estar vacías")
    matches = sum(value_a == value_b for value_a, value_b in zip(signature_a, signature_b))
    return matches / len(signature_a)
