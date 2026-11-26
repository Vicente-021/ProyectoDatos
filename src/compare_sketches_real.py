"""Compare MinHash and SuperMinHash on the same sampled real-document pairs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

if __package__:
    from .loader import DATASETS, load_20newsgroups
    from .minhash import MinHash, estimate_jaccard
    from .preprocessing import preprocess_to_tokens
    from .shingling import word_shingles
    from .superminhash import SuperMinHash
else:  # allows: python3 src/compare_sketches_real.py
    from loader import DATASETS, load_20newsgroups
    from minhash import MinHash, estimate_jaccard
    from preprocessing import preprocess_to_tokens
    from shingling import word_shingles
    from superminhash import SuperMinHash


def _aggregate_pair_measurements(pair_measurements: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for measurement in pair_measurements:
        grouped[("all", measurement["signature_size"], measurement["algorithm"])].append(
            measurement
        )
        grouped[
            (
                measurement["band"],
                measurement["signature_size"],
                measurement["algorithm"],
            )
        ].append(measurement)

    summaries = []
    for (band, signature_size, algorithm), rows in sorted(grouped.items()):
        biases = [row["mean_estimate"] - row["exact_jaccard"] for row in rows]
        summaries.append(
            {
                "band": band,
                "signature_size": signature_size,
                "algorithm": algorithm,
                "pairs": len(rows),
                "mean_exact_jaccard": statistics.fmean(
                    row["exact_jaccard"] for row in rows
                ),
                "mean_estimate": statistics.fmean(
                    row["mean_estimate"] for row in rows
                ),
                "mean_bias": statistics.fmean(biases),
                "mae": statistics.fmean(abs(value) for value in biases),
                "rmse": statistics.fmean(value * value for value in biases) ** 0.5,
                "mean_variance_across_seeds": statistics.fmean(
                    row["variance_across_seeds"] for row in rows
                ),
            }
        )
    return summaries


def compare_version(
    version: str,
    *,
    data_dir: Path,
    pair_manifest: Path,
    k: int = 5,
    signature_sizes: tuple[int, ...] = (32, 64, 128, 256),
    trials: int = 30,
    timing_repeats: int = 3,
    seed: int = 2026,
) -> dict:
    if version not in DATASETS:
        raise ValueError(f"Versión desconocida: {version}")
    if k < 1 or trials < 2 or timing_repeats < 1:
        raise ValueError("k debe ser positivo, trials >= 2 y timing_repeats >= 1")
    if not signature_sizes or any(size < 1 for size in signature_sizes):
        raise ValueError("Los tamaños de firma deben ser positivos")

    manifest = json.loads(pair_manifest.read_text(encoding="utf-8"))
    version_manifest = next(item for item in manifest if item["version"] == version)
    manifest_sizes = tuple(version_manifest["signature_sizes"])
    if signature_sizes != manifest_sizes:
        raise ValueError(
            f"Los tamaños de firma deben coincidir con el manifiesto: {manifest_sizes}"
        )

    documents = load_20newsgroups(data_dir, version)
    doc_by_id = {document.doc_id: document for document in documents}
    shingle_cache: dict[str, set[tuple[str, ...]]] = {}

    def get_shingles(doc_id: str) -> set[tuple[str, ...]]:
        if doc_id not in shingle_cache:
            tokens = preprocess_to_tokens(doc_by_id[doc_id].text)
            shingle_cache[doc_id] = word_shingles(tokens, k=k)
        return shingle_cache[doc_id]

    pairs = []
    for pair in version_manifest["sampled_pairs"]:
        shingles_a = get_shingles(pair["doc_a"])
        shingles_b = get_shingles(pair["doc_b"])
        intersection = len(shingles_a & shingles_b)
        union = len(shingles_a) + len(shingles_b) - intersection
        exact_jaccard = intersection / union if union else 0.0
        if abs(exact_jaccard - pair["exact_jaccard"]) > 1e-12:
            raise ValueError(f"El Jaccard del manifiesto no coincide: {pair['doc_a']}, {pair['doc_b']}")
        pairs.append(
            {
                "doc_a": pair["doc_a"],
                "doc_b": pair["doc_b"],
                "band": pair["band"],
                "exact_jaccard": exact_jaccard,
            }
        )

    sample_doc_ids = sorted(
        {pair["doc_a"] for pair in pairs} | {pair["doc_b"] for pair in pairs}
    )
    max_signature_size = max(signature_sizes)

    # Accuracy: same sampled document sets, seed sequence, trials, and m values.
    estimates: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for trial in range(trials):
        trial_seed = seed + trial

        minhash = MinHash(num_perm=max_signature_size, seed=trial_seed)
        min_signatures = {
            doc_id: minhash.signature(get_shingles(doc_id))
            for doc_id in sample_doc_ids
        }

        # SuperMinHash depends on m, so compute each requested signature size
        # separately rather than taking prefixes of a larger signature.
        for signature_size in signature_sizes:
            superminhash = SuperMinHash(num_perm=signature_size, seed=trial_seed)
            super_signatures = {
                doc_id: superminhash.signature(get_shingles(doc_id))
                for doc_id in sample_doc_ids
            }

            for pair in pairs:
                key = (pair["doc_a"], pair["doc_b"], signature_size, "SuperMinHash")
                estimates[key].append(
                    estimate_jaccard(
                        super_signatures[pair["doc_a"]],
                        super_signatures[pair["doc_b"]],
                    )
                )

        for pair in pairs:
            key = (pair["doc_a"], pair["doc_b"], max_signature_size, "MinHash")
            estimates[key].append(
                estimate_jaccard(
                    min_signatures[pair["doc_a"]],
                    min_signatures[pair["doc_b"]],
                )
            )
            for signature_size in signature_sizes:
                if signature_size == max_signature_size:
                    continue
                key = (pair["doc_a"], pair["doc_b"], signature_size, "MinHash")
                estimates[key].append(
                    estimate_jaccard(
                        min_signatures[pair["doc_a"]][:signature_size],
                        min_signatures[pair["doc_b"]][:signature_size],
                    )
                )

    pair_measurements = []
    for pair in pairs:
        for signature_size in signature_sizes:
            for algorithm in ("MinHash", "SuperMinHash"):
                values = estimates[
                    (pair["doc_a"], pair["doc_b"], signature_size, algorithm)
                ]
                mean_estimate = statistics.fmean(values)
                pair_measurements.append(
                    {
                        "version": version,
                        "doc_a": pair["doc_a"],
                        "doc_b": pair["doc_b"],
                        "band": pair["band"],
                        "exact_jaccard": pair["exact_jaccard"],
                        "signature_size": signature_size,
                        "algorithm": algorithm,
                        "trials": trials,
                        "mean_estimate": mean_estimate,
                        "mean_bias": mean_estimate - pair["exact_jaccard"],
                        "mae": abs(mean_estimate - pair["exact_jaccard"]),
                        "variance_across_seeds": statistics.variance(values),
                    }
                )

    # Timing: same precomputed shingle sets and document sample. Preprocessing
    # and pair selection are outside the timed region.
    sample_shingles = {doc_id: get_shingles(doc_id) for doc_id in sample_doc_ids}
    timing_rows = []
    for signature_size in signature_sizes:
        for repeat in range(timing_repeats):
            timing_seed = seed + 100_000 + repeat
            algorithms = (
                ("MinHash", MinHash(signature_size, timing_seed)),
                ("SuperMinHash", SuperMinHash(signature_size, timing_seed)),
            )
            if repeat % 2:
                algorithms = tuple(reversed(algorithms))

            for algorithm_name, sketch in algorithms:
                started = time.perf_counter()
                for doc_id in sample_doc_ids:
                    sketch.signature(sample_shingles[doc_id])
                elapsed = time.perf_counter() - started
                timing_rows.append(
                    {
                        "version": version,
                        "algorithm": algorithm_name,
                        "signature_size": signature_size,
                        "repeat": repeat,
                        "documents": len(sample_doc_ids),
                        "total_shingles": sum(
                            len(sample_shingles[doc_id]) for doc_id in sample_doc_ids
                        ),
                        "seconds": elapsed,
                        "milliseconds_per_document": (
                            elapsed * 1000 / len(sample_doc_ids)
                        ),
                    }
                )

    return {
        "version": version,
        "k_words": k,
        "pairs": len(pairs),
        "unique_documents": len(sample_doc_ids),
        "trials": trials,
        "timing_repeats": timing_repeats,
        "signature_sizes": list(signature_sizes),
        "accuracy_summary": _aggregate_pair_measurements(pair_measurements),
        "pair_measurements": pair_measurements,
        "timing_measurements": timing_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument(
        "--pair-manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "minhash_validation"
        / "real_pairs_summary.json",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "minhash_validation")
    parser.add_argument("--versions", nargs="+", choices=(*DATASETS,), default=list(DATASETS))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--signature-sizes", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for version in args.versions:
        print(f"\n=== Comparación real: {version} ===", flush=True)
        result = compare_version(
            version,
            data_dir=args.data_dir,
            pair_manifest=args.pair_manifest,
            k=args.k,
            signature_sizes=tuple(args.signature_sizes),
            trials=args.trials,
            timing_repeats=args.timing_repeats,
            seed=args.seed,
        )
        all_results.append(result)
        print(f"Pares: {result['pairs']}; documentos únicos muestreados: {result['unique_documents']}")
        for row in result["accuracy_summary"]:
            if row["band"] == "all":
                print(
                    f"{row['algorithm']:>12} m={row['signature_size']:>3}: "
                    f"bias={row['mean_bias']:+.4f}, MAE={row['mae']:.4f}, "
                    f"RMSE={row['rmse']:.4f}, var={row['mean_variance_across_seeds']:.6f}"
                )

        for size in args.signature_sizes:
            for algorithm in ("MinHash", "SuperMinHash"):
                times = [
                    row["milliseconds_per_document"]
                    for row in result["timing_measurements"]
                    if row["signature_size"] == size and row["algorithm"] == algorithm
                ]
                print(
                    f"  runtime {algorithm:>12} m={size:>3}: "
                    f"{statistics.median(times):.3f} ms/doc (mediana de {len(times)} reps)"
                )

    summary_path = args.output_dir / "real_sketch_comparison.json"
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

    pair_path = args.output_dir / "real_sketch_pair_measurements.csv"
    pair_fields = list(all_results[0]["pair_measurements"][0])
    with pair_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=pair_fields, lineterminator="\n")
        writer.writeheader()
        for result in all_results:
            writer.writerows(result["pair_measurements"])

    timing_path = args.output_dir / "real_sketch_runtime.csv"
    timing_fields = list(all_results[0]["timing_measurements"][0])
    with timing_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=timing_fields, lineterminator="\n")
        writer.writeheader()
        for result in all_results:
            writer.writerows(result["timing_measurements"])

    print(f"\nResumen: {summary_path}")
    print(f"Errores por par: {pair_path}")
    print(f"Tiempos: {timing_path}")


if __name__ == "__main__":
    main()
