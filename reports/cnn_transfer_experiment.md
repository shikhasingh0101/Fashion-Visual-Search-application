# ResNet50 Transfer-Learning Experiment

- Date (UTC): 2026-12-05T09:11:18.051965+00:00
- Device: mps
- Architecture: ResNet50 with frozen ImageNet backbone
- Dataset: 500 products
- Classification split: 399 train / 100 validation
- CNN embeddings: 500 × 2048

## Classification results

- Validation accuracy: 0.9000
- Validation macro F1: 0.8870

| Epoch | Train loss | Train accuracy | Validation accuracy | Validation macro F1 |
|---:|---:|---:|---:|---:|
| 1 | 1.1708 | 0.6842 | 0.8400 | 0.8105 |
| 2 | 0.6070 | 0.8521 | 0.8800 | 0.8497 |
| 3 | 0.4327 | 0.8997 | 0.9000 | 0.8870 |

## Retrieval comparison

Both models were evaluated on the same deterministic query IDs, using the same category relevance definition.

| Metric | ViT | ResNet50 CNN |
|---|---:|---:|
| Recall@1 | 0.0134 | 0.0135 |
| Recall@5 | 0.0663 | 0.0659 |
| Recall@10 | 0.1282 | 0.1263 |
| Precision@1 | 0.8000 | 0.8000 |
| Precision@5 | 0.8000 | 0.8000 |
| Precision@10 | 0.7867 | 0.7733 |
| Lookup p50 (ms) | 3.836 | 3.498 |
| Lookup p95 (ms) | 16.751 | 5.311 |
| Lookup mean (ms) | 6.467 | 3.774 |

## Embedding extraction

- Embedding dimension: 2048
- Total products embedded: 500
- Total extraction time: 6.501 seconds
- Average extraction time per image: 13.002 ms

## Methodology and limitations

- The ResNet50 convolutional backbone remains frozen; only the classification head is trained.
- Classification excludes categories with fewer than two examples; all 500 products receive embeddings.
- Retrieval relevance is defined by master category, not human judgments.
- Lookup latency measures SQLite retrieval only and excludes image embedding inference.
- A small dataset and short training run limit generalization claims.

## Generated artifacts

- CNN feature database: `data/feature_store_cnn.db`
- Classifier checkpoint: `models/resnet50-fashion-classifier.pt`
- Machine-readable report: `reports/cnn_transfer_experiment.json`
