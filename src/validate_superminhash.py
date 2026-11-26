"""Compare SuperMinHash against MinHash and the variance formula from Ertl (2017)."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path

if __package__:
    from .minhash import estimate_jaccard
    from .superminhash import SuperMinHash
    from .validate_minhash import make_set_pair
else:  # allows: python3 src/validate_superminhash.py
    from minhash import estimate_jaccard
    from superminhash import SuperMinHash
    from validate_minhash import make_set_pair


def alpha_factor(signature_size: int, union_size: int) -> float:
    """Paper Eq. (7), computed exactly before conversion to float."""
    if signature_size < 2 or union_size < 2:
        raise ValueError("Se requiere m >= 2 y |A ∪ B| >= 2")
    numerator = sum(
        (index**union_size)
        * (
            (index + 1) ** union_size
            + (index - 1) ** union_size
            - 2 * index**union_size
        )
        for index in range(1, signature_size)
    )
    denominator = (
        (signature_size - 1) ** (union_size - 1)
        * signature_size**union_size
        * (union_size - 1)
    )
    return float(1 - Fraction(numerator, denominator))


def load_minhash_results(path: Path) -> dict[tuple[int, Fraction, int], dict]:
    results = {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = (
                int(row["union_size"]),
                Fraction(row["target_jaccard"]),
                int(row["signature_size"]),
            )
            results[key] = row
    if not results:
        raise ValueError(f"No hay resultados MinHash en {path}")
    return results


def validate_superminhash(
    minhash_results: dict[tuple[int, Fraction, int], dict],
    *,
    trials: int = 1000,
    seed: int = 2026,
) -> list[dict]:
    if trials < 2:
        raise ValueError("Se requieren al menos dos semillas para estimar varianza")

    rows = []
    cases: dict[tuple[int, Fraction], list[tuple[int, dict]]] = {}
    for (union_size, target_jaccard, signature_size), minhash_row in minhash_results.items():
        cases.setdefault((union_size, target_jaccard), []).append((signature_size, minhash_row))

    for (union_size, target_jaccard), signature_cases in sorted(cases.items()):
        set_a, set_b, exact_jaccard = make_set_pair(union_size, str(float(target_jaccard)))
        for signature_size, minhash_row in sorted(signature_cases):
            estimates = []
            started = time.perf_counter()
            for trial in range(trials):
                sketch = SuperMinHash(num_perm=signature_size, seed=seed + trial)
                signature_a = sketch.signature(set_a)
                signature_b = sketch.signature(set_b)
                estimates.append(estimate_jaccard(signature_a, signature_b))
            elapsed = time.perf_counter() - started

            empirical_mean = statistics.fmean(estimates)
            empirical_variance = statistics.variance(estimates)
            theoretical_minhash_variance = (
                exact_jaccard * (1 - exact_jaccard) / signature_size
            )
            alpha = alpha_factor(signature_size, union_size)
            theoretical_super_variance = theoretical_minhash_variance * alpha
            minhash_variance = float(minhash_row["variance"])
            rows.append(
                {
                    "union_size": union_size,
                    "target_jaccard": float(target_jaccard),
                    "exact_jaccard": exact_jaccard,
                    "signature_size": signature_size,
                    "trials": trials,
                    "super_mean_estimate": empirical_mean,
                    "super_bias": empirical_mean - exact_jaccard,
                    "super_variance": empirical_variance,
                    "super_mse": statistics.fmean(
                        (estimate - exact_jaccard) ** 2 for estimate in estimates
                    ),
                    "minhash_mean_estimate": float(minhash_row["mean_estimate"]),
                    "minhash_bias": float(minhash_row["bias"]),
                    "minhash_variance": minhash_variance,
                    "minhash_mse": float(minhash_row["mse"]),
                    "alpha_theory": alpha,
                    "theoretical_minhash_variance": theoretical_minhash_variance,
                    "theoretical_super_variance": theoretical_super_variance,
                    "super_to_minhash_empirical_variance_ratio": (
                        empirical_variance / minhash_variance
                        if minhash_variance
                        else None
                    ),
                    "super_to_theoretical_variance_ratio": (
                        empirical_variance / theoretical_super_variance
                        if theoretical_super_variance
                        else None
                    ),
                    "super_signature_seconds": elapsed,
                }
            )
    return rows


def summarize(rows: Iterable[dict]) -> dict:
    data = list(rows)
    empirical_ratios = [
        row["super_to_minhash_empirical_variance_ratio"]
        for row in data
        if row["super_to_minhash_empirical_variance_ratio"] is not None
    ]
    theory_ratios = [
        row["super_to_theoretical_variance_ratio"]
        for row in data
        if row["super_to_theoretical_variance_ratio"] is not None
    ]
    mean_abs_bias = statistics.fmean(abs(row["super_bias"]) for row in data)
    minhash_mean_abs_bias = statistics.fmean(abs(row["minhash_bias"]) for row in data)
    return {
        "cases": len(data),
        "mean_absolute_bias_superminhash": mean_abs_bias,
        "mean_absolute_bias_minhash": minhash_mean_abs_bias,
        "super_to_minhash_empirical_variance_ratio_range": [
            min(empirical_ratios),
            max(empirical_ratios),
        ],
        "super_to_theoretical_variance_ratio_range": [
            min(theory_ratios),
            max(theory_ratios),
        ],
        "note": (
            "MinHash reference results come from the matching synthetic sweep. "
            "SuperMinHash uses the same cases and seed sequence; this is an empirical "
            "comparison, not a proof of the paper's assumptions."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--minhash-results",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "minhash_validation"
        / "expanded_union_sweep.csv",
    )
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "minhash_validation"
        / "minhash_vs_superminhash.csv",
    )
    args = parser.parse_args()
    if not args.minhash_results.exists():
        parser.error(f"No existe el CSV de referencia MinHash: {args.minhash_results}")

    minhash_results = load_minhash_results(args.minhash_results)
    rows = validate_superminhash(minhash_results, trials=args.trials, seed=args.seed)
    summary = summarize(rows)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Casos comparados: {summary['cases']}; trials/caso: {args.trials}")
    print(
        "Sesgo absoluto medio: "
        f"MinHash={summary['mean_absolute_bias_minhash']:.5f}; "
        f"SuperMinHash={summary['mean_absolute_bias_superminhash']:.5f}"
    )
    print(
        "Razón de varianzas empíricas Super/MinHash: "
        f"{summary['super_to_minhash_empirical_variance_ratio_range'][0]:.3f}–"
        f"{summary['super_to_minhash_empirical_variance_ratio_range'][1]:.3f}"
    )
    print(
        "Razón varianza Super observada/teórica: "
        f"{summary['super_to_theoretical_variance_ratio_range'][0]:.3f}–"
        f"{summary['super_to_theoretical_variance_ratio_range'][1]:.3f}"
    )
    print(f"CSV: {args.output}")
    print(f"Resumen: {summary_path}")


if __name__ == "__main__":
    main()
