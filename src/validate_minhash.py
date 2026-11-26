"""Validate MinHash estimation on synthetic sets with known Jaccard similarity."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from fractions import Fraction
from pathlib import Path

if __package__:
    from .minhash import MinHash, estimate_jaccard
else:  # allows: python3 src/validate_minhash.py
    from minhash import MinHash, estimate_jaccard


def make_set_pair(union_size: int, target_jaccard: str) -> tuple[set[tuple[str, ...]], set[tuple[str, ...]], float]:
    """Make two disjointly named sets with a controlled intersection."""
    if union_size < 2:
        raise ValueError("union_size debe ser al menos 2")
    target = Fraction(target_jaccard)
    if target < 0 or target > 1:
        raise ValueError("Jaccard objetivo debe estar entre 0 y 1")

    shared_count = round(target * union_size)
    shared_count = min(union_size, max(0, shared_count))
    exclusive_count = union_size - shared_count
    only_a = exclusive_count // 2
    only_b = exclusive_count - only_a

    shared = {(f"shared-{index}",) for index in range(shared_count)}
    set_a = shared | {(f"only-a-{index}",) for index in range(only_a)}
    set_b = shared | {(f"only-b-{index}",) for index in range(only_b)}
    exact_jaccard = len(set_a & set_b) / len(set_a | set_b)
    return set_a, set_b, exact_jaccard


def validate_minhash(
    *,
    trials: int = 100,
    union_sizes: tuple[int, ...] = (30, 100),
    target_jaccards: tuple[str, ...] = ("0.2", "0.5", "0.8"),
    signature_sizes: tuple[int, ...] = (32, 64, 128),
    seed: int = 2026,
) -> list[dict]:
    if trials < 2:
        raise ValueError("Se requieren al menos dos trials para estimar varianza")
    if not signature_sizes or any(size < 1 for size in signature_sizes):
        raise ValueError("Los tamaños de firma deben ser positivos")

    max_size = max(signature_sizes)
    rows: list[dict] = []

    for union_size in union_sizes:
        for target in target_jaccards:
            set_a, set_b, exact_jaccard = make_set_pair(union_size, target)
            estimates = {size: [] for size in signature_sizes}

            for trial in range(trials):
                sketch = MinHash(num_perm=max_size, seed=seed + trial)
                signature_a = sketch.signature(set_a)
                signature_b = sketch.signature(set_b)
                for size in signature_sizes:
                    estimates[size].append(
                        estimate_jaccard(signature_a[:size], signature_b[:size])
                    )

            for size in signature_sizes:
                values = estimates[size]
                empirical_mean = statistics.fmean(values)
                empirical_variance = statistics.variance(values)
                theoretical_variance = exact_jaccard * (1 - exact_jaccard) / size
                rows.append(
                    {
                        "union_size": union_size,
                        "target_jaccard": target,
                        "exact_jaccard": exact_jaccard,
                        "signature_size": size,
                        "trials": trials,
                        "mean_estimate": empirical_mean,
                        "bias": empirical_mean - exact_jaccard,
                        "variance": empirical_variance,
                        "theoretical_variance": theoretical_variance,
                        "variance_ratio": (
                            empirical_variance / theoretical_variance
                            if theoretical_variance
                            else None
                        ),
                        "mse": statistics.fmean(
                            (estimate - exact_jaccard) ** 2 for estimate in values
                        ),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--union-sizes", nargs="+", type=int, default=[30, 100])
    parser.add_argument("--jaccards", nargs="+", default=["0.2", "0.5", "0.8"])
    parser.add_argument("--signature-sizes", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "minhash_validation" / "pilot.csv",
    )
    args = parser.parse_args()
    if any(size < 2 for size in args.union_sizes):
        parser.error("todos los tamaños de unión deben ser al menos 2")
    try:
        rows = validate_minhash(
            trials=args.trials,
            union_sizes=tuple(args.union_sizes),
            target_jaccards=tuple(args.jaccards),
            signature_sizes=tuple(args.signature_sizes),
            seed=args.seed,
        )
    except ValueError as error:
        parser.error(str(error))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "seed": args.seed,
        "trials": args.trials,
        "union_sizes": args.union_sizes,
        "target_jaccards": args.jaccards,
        "signature_sizes": args.signature_sizes,
        "output_csv": str(args.output),
        "interpretation": (
            "Exploratory validation of the current pseudo-random hash family; "
            "not a proof of min-wise independence."
        ),
    }
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Casos experimentales: {len(rows)}")
    print(f"CSV: {args.output}")
    print(f"Configuración: {metadata_path}")
    for row in rows:
        print(
            f"u={row['union_size']:>4}, J={row['exact_jaccard']:.3f}, "
            f"m={row['signature_size']:>3}: mean={row['mean_estimate']:.3f}, "
            f"bias={row['bias']:+.3f}, var_ratio={row['variance_ratio']:.3f}"
        )


if __name__ == "__main__":
    main()
