# 10-minute viva plan and likely questions

## Suggested timing
- 0:00–1:00 — Problem, user journey and objectives.
- 1:00–2:30 — Architecture: offline pipeline, online store, API, UI.
- 2:30–4:00 — CNN transfer learning vs ViT; patch tokens and self-attention.
- 4:00–5:30 — Feature contract, training-serving skew and Feast.
- 5:30–7:00 — Demo search and feature metadata/freshness.
- 7:00–8:30 — Recall@K, p50/p95 latency, SLA results and evaluation labels.
- 8:30–10:00 — limitations, deployment constraints and future scope.

## Questions with answer points

1. **Why a feature store?** Compute embeddings once, serve them quickly, reuse them across retrieval/ranking/analytics, track versions and freshness.
2. **What must be consistent offline and online?** Image decode, resize/crop, normalization, checkpoint/revision, pooling, dimension, vector normalization and feature version.
3. **What is training-serving skew?** A difference between training-time and inference-time feature representations or transformations that degrades predictions.
4. **How does Feast help?** Central feature definitions, historical/point-in-time retrieval, online materialization and consistent feature contracts; ANN search remains a separate concern.
5. **When does an embedding go stale?** Source image changed, input metadata affecting image selection changed, model/preprocessing changed, or age exceeded SLA.
6. **Why ViT?** Patch tokenization and global self-attention capture relationships across image regions; pretrained representations transfer well.
7. **What is a patch embedding?** A flattened image patch projected to a vector and combined with positional information.
8. **How does CNN differ?** Convolutional locality and weight sharing create hierarchical local features; ViT uses token self-attention for global context.
9. **What is Recall@K?** Fraction of relevant items retrieved in the top K; here category-match is a weak proxy label.
10. **Why cosine similarity?** It compares vector direction and is convenient for normalized embeddings; normalized dot product equals cosine similarity.
11. **Why not brute force in production?** O(ND) exact search grows linearly; use ANN such as HNSW/IVF and evaluate recall-latency trade-off.
12. **Three limitations?** Demo histogram is not semantic, relevance labels are weak, exact search doesn't scale; also model resource and Feast setup constraints.
13. **How to refresh features?** Detect source changes, enqueue affected IDs, recompute using pinned model, upsert versioned features, update vector index and monitor stale fraction.
14. **How to avoid mixed-model vectors?** Separate index by model version; rebuild and validate, then switch alias/traffic.
15. **What evidence supports the result?** Re-run the benchmark script on the declared dataset and hardware; report actual metrics, not estimated numbers.
