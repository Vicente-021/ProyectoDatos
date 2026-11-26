"""Evaluate MinHash estimates on exact-Jaccard pairs from 20 Newsgroups."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

if __package__:
    from .loader import DATASETS, Document, load_20newsgroups
    from .minhash import MinHash, estimate_jaccard
    from .preprocessing import preprocess_to_tokens
    from .shingling import word_shingles
else:  # allows: python3 src/validate_minhash_real.py
    from loader import DATASETS, Document, load_20newsgroups
    from minhash import MinHash, estimate_jaccard
    from preprocessing import preprocess_to_tokens
    from shingling import word_shingles


POSITIVE_BANDS = ("0.5-0.7", "0.7-0.9", "0.9-1.0")


def select_positive_pairs(
    baseline_csv: Path, pairs_per_band: int, seed: int
) -> list[dict]:
    """Sample exact pairs from the Jaccard >= 0.5 baseline, stratified by score."""
    grouped: dict[str, list[dict]] = {band: [] for band in POSITIVE_BANDS}
    with baseline_csv.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            score = float(row["jaccard"])
            if score < 0.7:
                band = "0.5-0.7"
            elif score < 0.9:
                band = "0.7-0.9"
            else:
                band = "0.9-1.0"
            grouped[band].append(
                {
                    "doc_a": row["doc_a"],
                    "doc_b": row["doc_b"],
                    "exact_jaccard_from_baseline": score,
                    "band": band,
                }
            )

    rng = random.Random(seed)
    selected = []
    for band in POSITIVE_BANDS:
        pool = grouped[band]
        if not pool:
            continue
        selected.extend(rng.sample(pool, min(pairs_per_band, len(pool))))
    return selected


def _summarize_measurements(measurements: list[dict], signature_size: int) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    grouped["all"] = measurements
    for record in measurements:
        grouped[record["band"]].append(record)

    rows = []
    for band, records in sorted(grouped.items()):
        if not records:
            continue
        biases = [r["mean_estimate"] - r["exact_jaccard"] for r in records]
        absolute_errors = [abs(value) for value in biases]
        squared_errors = [value * value for value in biases]
        empirical_variances = [r["empirical_variance"] for r in records]
        expected_variances = [
            r["exact_jaccard"] * (1 - r["exact_jaccard"]) / signature_size
            for r in records
        ]
        rows.append(
            {
                "band": band,
                "pairs": len(records),
                "mean_exact_jaccard": statistics.fmean(
                    r["exact_jaccard"] for r in records
                ),
                "mean_estimated_jaccard": statistics.fmean(
                    r["mean_estimate"] for r in records
                ),
                "mean_bias": statistics.fmean(biases),
                "mean_absolute_error": statistics.fmean(absolute_errors),
                "rmse": statistics.fmean(squared_errors) ** 0.5,
                "mean_empirical_variance_across_seeds": statistics.fmean(
                    empirical_variances
                ),
                "mean_theoretical_variance": statistics.fmean(expected_variances),
            }
        )
    return {"signature_size": signature_size, "by_band": rows}


def evaluate_version(
    version: str,
    *,
    data_dir: Path,
    baseline_dir: Path,
    pairs_per_band: int = 10,
    random_pairs: int = 10,
    trials: int = 30,
    signature_sizes: tuple[int, ...] = (32, 64, 128, 256),
    k: int = 5,
    seed: int = 2026,
) -> dict:
    if version not in DATASETS:
        raise ValueError(f"Versión desconocida: {version}")
    if pairs_per_band < 0 or random_pairs < 0:
        raise ValueError("Los tamaños de muestra no pueden ser negativos")
    if trials < 2:
        raise ValueError("Se requieren al menos dos semillas")
    if not signature_sizes or any(size < 1 for size in signature_sizes):
        raise ValueError("Los tamaños de firma deben ser positivos")

    documents = load_20newsgroups(data_dir, version)
    doc_index = {document.doc_id: index for index, document in enumerate(documents)}
    baseline_csv = baseline_dir / f"pairs_{version}_k{k}_t0p5.csv"
    positive_pairs = select_positive_pairs(baseline_csv, pairs_per_band, seed)

    # Cache only shingle sets that are actually involved in the sampled pairs.
    shingle_cache: dict[int, set[tuple[str, ...]]] = {}

    def shingles_for(doc_index_value: int) -> set[tuple[str, ...]]:
        if doc_index_value not in shingle_cache:
            tokens = preprocess_to_tokens(documents[doc_index_value].text)
            shingle_cache[doc_index_value] = word_shingles(tokens, k=k)
        return shingle_cache[doc_index_value]

    selected_keys: set[tuple[int, int]] = set()
    selected_pairs: list[dict] = []
    for pair in positive_pairs:
        index_a = doc_index[pair["doc_a"]]
        index_b = doc_index[pair["doc_b"]]
        key = tuple(sorted((index_a, index_b)))
        if key in selected_keys:
            continue
        selected_keys.add(key)
        set_a, set_b = shingles_for(index_a), shingles_for(index_b)
        intersection = len(set_a & set_b)
        union = len(set_a) + len(set_b) - intersection
        exact = intersection / union if union else 0.0
        selected_pairs.append(
            {
                "index_a": index_a,
                "index_b": index_b,
                "doc_a": pair["doc_a"],
                "doc_b": pair["doc_b"],
                "band": pair["band"],
                "exact_jaccard": exact,
            }
        )

    rng = random.Random(seed + 1)
    random_selected = 0
    attempts = 0
    max_attempts = max(1000, random_pairs * 1000)
    while random_selected < random_pairs and attempts < max_attempts:
        attempts += 1
        index_a, index_b = rng.sample(range(len(documents)), 2)
        key = tuple(sorted((index_a, index_b)))
        if key in selected_keys:
            continue
        set_a, set_b = shingles_for(index_a), shingles_for(index_b)
        if not set_a or not set_b:
            # MinHash signatures are undefined for empty sets.
            continue
        intersection = len(set_a & set_b)
        union = len(set_a) + len(set_b) - intersection
        exact = intersection / union if union else 0.0
        if exact >= 0.5:
            continue
        selected_keys.add(key)
        selected_pairs.append(
            {
                "index_a": index_a,
                "index_b": index_b,
                "doc_a": documents[index_a].doc_id,
                "doc_b": documents[index_b].doc_id,
                "band": "random-below-0.5",
                "exact_jaccard": exact,
            }
        )
        random_selected += 1

    if random_selected < random_pairs:
        raise RuntimeError(
            f"Solo se encontraron {random_selected} pares aleatorios con Jaccard < 0.5"
        )

    max_signature_size = max(signature_sizes)
    doc_ids = sorted({index for pair in selected_pairs for index in (pair["index_a"], pair["index_b"])})
    estimates_by_size: dict[int, dict[tuple[int, int], list[float]]] = {
        size: {tuple(sorted((pair["index_a"], pair["index_b"]))): [] for pair in selected_pairs}
        for size in signature_sizes
    }
    exact_by_pair = {
        tuple(sorted((pair["index_a"], pair["index_b"]))): pair["exact_jaccard"]
        for pair in selected_pairs
    }

    for trial in range(trials):
        sketch = MinHash(num_perm=max_signature_size, seed=seed + trial)
        signatures = {
            index: sketch.signature(shingles_for(index))
            for index in doc_ids
        }
        for pair in selected_pairs:
            key = tuple(sorted((pair["index_a"], pair["index_b"])))
            for size in signature_sizes:
                estimates_by_size[size][key].append(
                    estimate_jaccard(signatures[pair["index_a"]][:size], signatures[pair["index_b"]][:size])
                )

    summaries = []
    pair_measurements = []
    for size in signature_sizes:
        measurements = []
        for pair in selected_pairs:
            key = tuple(sorted((pair["index_a"], pair["index_b"])))
            estimates = estimates_by_size[size][key]
            measurement = {
                "band": pair["band"],
                "exact_jaccard": exact_by_pair[key],
                "mean_estimate": statistics.fmean(estimates),
                "empirical_variance": statistics.variance(estimates),
            }
            measurements.append(measurement)
            pair_measurements.append(
                {
                    "version": version,
                    "doc_a": pair["doc_a"],
                    "doc_b": pair["doc_b"],
                    "band": pair["band"],
                    "exact_jaccard": pair["exact_jaccard"],
                    "signature_size": size,
                    "trials": trials,
                    "mean_estimate": measurement["mean_estimate"],
                    "bias": measurement["mean_estimate"] - pair["exact_jaccard"],
                    "empirical_variance": measurement["empirical_variance"],
                }
            )
        summaries.append(_summarize_measurements(measurements, size))

    return {
        "version": version,
        "k_words": k,
        "pairs_per_positive_band": pairs_per_band,
        "random_pairs_below_jaccard_0.5": random_selected,
        "trials": trials,
        "signature_sizes": list(signature_sizes),
        "sampled_pairs": selected_pairs,
        "summaries": summaries,
        "pair_measurements": pair_measurements,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--baseline-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "baselines")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "minhash_validation")
    parser.add_argument("--versions", nargs="+", choices=(*DATASETS,), default=list(DATASETS))
    parser.add_argument("--pairs-per-band", type=int, default=10)
    parser.add_argument("--random-pairs", type=int, default=10)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--signature-sizes", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    for version in args.versions:
        print(f"\n=== MinHash en pares reales: {version} ===", flush=True)
        result = evaluate_version(
            version,
            data_dir=args.data_dir,
            baseline_dir=args.baseline_dir,
            pairs_per_band=args.pairs_per_band,
            random_pairs=args.random_pairs,
            trials=args.trials,
            signature_sizes=tuple(args.signature_sizes),
            k=args.k,
            seed=args.seed,
        )
        all_results.append(result)
        for summary in result["summaries"]:
            overall = next(
                row for row in summary["by_band"] if row["band"] == "all"
            )
            print(
                f"m={summary['signature_size']:>3}: pairs={overall['pairs']:>3}, "
                f"mean_bias={overall['mean_bias']:+.4f}, "
                f"MAE={overall['mean_absolute_error']:.4f}, "
                f"RMSE={overall['rmse']:.4f}, "
                f"empirical_var={overall['mean_empirical_variance_across_seeds']:.6f}, "
                f"theoretical_var={overall['mean_theoretical_variance']:.6f}"
            )

    summary_path = args.output_dir / "real_pairs_summary.json"
    summary_path.write_text(
        json.dumps(
            [
                {key: value for key, value in result.items() if key != "pair_measurements"}
                for result in all_results
            ],
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    measurements_path = args.output_dir / "real_pairs_measurements.csv"
    with measurements_path.open("w", newline="", encoding="utf-8") as output:
        fields = (
            "version",
            "doc_a",
            "doc_b",
            "band",
            "exact_jaccard",
            "signature_size",
            "trials",
            "mean_estimate",
            "bias",
            "empirical_variance",
        )
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for result in all_results:
            writer.writerows(result["pair_measurements"])
    print(f"\nResumen: {summary_path}")
    print(f"Mediciones: {measurements_path}")


if __name__ == "__main__":
    main()
