"""Reproducible, category-stratified retrieval evaluation."""
import argparse
import random
import time
from collections import Counter, defaultdict

import numpy as np

from src.store import FeatureStore


def select_stratified_queries(rows, query_limit=30, seed=42):
    """Select queries evenly across categories using a fixed random seed."""
    groups = defaultdict(list)

    for row in rows:
        category = str(row.get("category") or "Unknown")
        groups[category].append(row)

    # A category needs at least two products to have relevant results.
    eligible = {
        category: items
        for category, items in groups.items()
        if len(items) >= 2
    }

    if not eligible:
        raise SystemExit("No category has at least two indexed products.")

    rng = random.Random(seed)

    for items in eligible.values():
        rng.shuffle(items)

    selected = []
    categories = sorted(eligible)

    # Round-robin selection gives categories balanced representation.
    while len(selected) < min(query_limit, sum(map(len, eligible.values()))):
        added = False

        for category in categories:
            if eligible[category] and len(selected) < query_limit:
                selected.append(eligible[category].pop())
                added = True

        if not added:
            break

    return selected, groups


def evaluate(db, ks=(1, 5, 10), queries=30, seed=42):
    store = FeatureStore(db)
    rows = store.all()

    if len(rows) < 2:
        raise SystemExit("Index at least 2 products first.")

    if not ks or any(k < 1 for k in ks):
        raise SystemExit("All K values must be positive.")

    query_rows, all_groups = select_stratified_queries(
        rows, query_limit=queries, seed=seed
    )

    recall = {k: [] for k in ks}
    precision = {k: [] for k in ks}
    latencies = []

    query_category_counts = Counter(
        str(row.get("category") or "Unknown")
        for row in query_rows
    )

    for row in query_rows:
        query_vector = np.frombuffer(
            row["embedding"], dtype=np.float32
        )

        start = time.perf_counter()
        results = store.search(query_vector, max(ks) + 1)
        latencies.append(
            (time.perf_counter() - start) * 1000
        )

        # Remove the query product itself from the ranked results.
        ranked = [
            result["product_id"]
            for result in results
            if result["product_id"] != row["product_id"]
        ]

        query_category = str(row.get("category") or "Unknown")

        relevant = {
            item["product_id"]
            for item in rows
            if str(item.get("category") or "Unknown") == query_category
            and item["product_id"] != row["product_id"]
        }

        for k in ks:
            top_k = ranked[:k]
            hits = len(set(top_k) & relevant)

            recall[k].append(
                hits / len(relevant) if relevant else 0.0
            )

            precision[k].append(
                hits / min(k, len(ranked))
                if ranked else 0.0
            )

    print("\n===== STRATIFIED RETRIEVAL EVALUATION =====")
    print("Database:", db)
    print("Indexed products:", len(rows))
    print("Evaluation queries:", len(query_rows))
    print("Random seed:", seed)

    print("\nCategory distribution:")
    for category, count in sorted(query_category_counts.items()):
        print(f"{category}: {count} queries")

    excluded = [
        category
        for category, items in all_groups.items()
        if len(items) < 2
    ]

    if excluded:
        print("\nCategories excluded (fewer than 2 products):")
        print(", ".join(sorted(excluded)))

    print("\nRecall@K (macro-average across queries):")
    for k in ks:
        print(f"Recall@{k}: {np.mean(recall[k]):.4f}")

    print("\nPrecision@K (macro-average across queries):")
    for k in ks:
        print(f"Precision@{k}: {np.mean(precision[k]):.4f}")

    print("\nOnline lookup latency:")
    print("p50 (ms):", round(float(np.percentile(latencies, 50)), 3))
    print("p95 (ms):", round(float(np.percentile(latencies, 95)), 3))
    print("Mean (ms):", round(float(np.mean(latencies)), 3))

    stats = store.stats()

    print("\nFeature freshness:")
    print("Freshness SLA:", stats["freshness_sla_hours"], "hours")
    print("Stale embeddings:", stats["stale_features"])
    print("Model versions:", stats["model_versions"])
    print("Embedding dimensions:", stats["dimension_counts"])

    print("\nEvaluation methodology:")
    print("- Query selection: deterministic category-stratified sampling.")
    print("- Relevance: same master category, excluding the query product.")
    print("- Recall@K: relevant retrieved products / all relevant products.")
    print("- Precision@K: relevant retrieved products / retrieved positions.")
    print("- Latency: database lookup only, excluding image inference.")
    print("- Metrics are category-based proxies, not human relevance judgments.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db", default="data/feature_store_vit.db"
    )
    parser.add_argument("--queries", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    evaluate(
        args.db,
        queries=args.queries,
        seed=args.seed
    )
