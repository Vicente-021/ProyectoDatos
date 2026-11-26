"""Shared types and helpers for set-signature algorithms."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from typing import Protocol, TypeAlias


SignatureValue: TypeAlias = int | float
Signature: TypeAlias = tuple[SignatureValue, ...]
Shingle: TypeAlias = Sequence[str]


class SetSketch(Protocol):
    """Common structural API implemented by MinHash and SuperMinHash."""

    num_perm: int
    seed: int

    def signature(self, shingles: Iterable[Shingle]) -> Signature: ...


def shingle_fingerprint(shingle: Shingle) -> int:
    """Return a stable 64-bit fingerprint for a token shingle."""
    encoded = "\0".join(shingle).encode("utf-8")
    digest = hashlib.blake2b(
        encoded,
        digest_size=8,
        person=b"doc-minhash-v1",
    ).digest()
    return int.from_bytes(digest, byteorder="big")


def element_seed(fingerprint: int, seed: int, algorithm: str) -> int:
    """Derive a reproducible PRNG seed for one shingle and one algorithm."""
    payload = f"{algorithm}:{seed}:{fingerprint}".encode("ascii")
    digest = hashlib.blake2b(
        payload,
        digest_size=16,
        person=b"set-sketch-seed",
    ).digest()
    return int.from_bytes(digest, byteorder="big")


def estimate_jaccard(
    signature_a: Sequence[SignatureValue],
    signature_b: Sequence[SignatureValue],
) -> float:
    """Estimate Jaccard as the fraction of matching signature positions."""
    if len(signature_a) != len(signature_b):
        raise ValueError("Las firmas deben tener el mismo tamaño")
    if not signature_a:
        raise ValueError("Las firmas no pueden estar vacías")
    matches = sum(value_a == value_b for value_a, value_b in zip(signature_a, signature_b))
    return matches / len(signature_a)
