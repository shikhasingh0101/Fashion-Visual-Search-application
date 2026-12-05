# Visual Search Feature Store for Fashion

## Abstract

This project builds a reproducible visual product retrieval prototype for an e-commerce catalog. A customer submits a product or inspiration photograph; the system embeds the image, compares it with catalog vectors and returns visually similar items. The engineering objective is to compute expensive image features once, reuse them online, and keep the training and serving representations consistent. The solution combines a computer-vision embedding pipeline, a versioned online feature store, an API, a user interface, and evaluation scripts.

## Problem and objectives

Text search is useful when a shopper knows a product name, but it is less effective for visual attributes such as silhouette, print, color combination, or style. Recomputing embeddings for every catalog item at request time would add unnecessary cost and latency. The proposed architecture separates offline feature generation from online retrieval. It demonstrates feature reuse, freshness tracking, training-serving skew prevention, CNN transfer learning, and the ViT patch/self-attention concepts relevant to modern visual representation learning.

## Dataset exploration and quality

The bundled subset contains 500 product records and 500 matching images. Product IDs are unique. The `usage` field has 12 missing values; the other inspected metadata columns have no blank values in this subset. Master-category counts are: Apparel 128, Accessories 103, Footwear 98, Personal Care 74, Free Items 71, Sporting Goods 25, Home 1. The most frequent base colours are Black 119, White 68, Blue 47. These observations motivate category-stratified query sampling. Since most metadata columns are categorical, a Pearson correlation matrix is not appropriate without engineering numeric features. Detailed counts and charts are provided in `reports/eda_summary.md`.

## Architecture and implementation

The offline pipeline reads product metadata from the Fashion Product Images dataset, locates each image, applies the selected image processor, and computes a normalized feature vector. Each vector is stored with product ID, title, category, image path, vector dimension, model version, source version, creation time, and update time. The SQLite table acts as a portable online feature store for the prototype. At query time, FastAPI receives an image, applies the same embedding model, normalizes the query vector, and performs cosine similarity against indexed vectors. Streamlit presents the results and operational feature-health metrics.

Two backends are included. The `vit` backend uses the pretrained `google/vit-base-patch16-224-in21k` model and CLS-token representation. It is the intended semantic embedding path. The `histogram` backend is a deterministic color histogram plus coarse spatial descriptor, used for a fast no-download demo. It is deliberately labeled as a baseline; it does not provide the semantic capacity of a ViT. A separate ResNet50 transfer-learning script demonstrates the CNN approach for supervised product-category classification.

Feast is studied as the feature definition, historical retrieval, and online materialization layer. The included Feast repository skeleton defines a product entity and a versioned feature view with a 24-hour TTL. In a production system, Feast can maintain consistent feature contracts and point-in-time training data, while a vector database such as FAISS, Qdrant, Milvus, or pgvector performs approximate nearest-neighbor retrieval. Feast and a vector index have complementary responsibilities: a feature store manages feature lifecycle and consistency; an ANN index optimizes vector search.

## Feature consistency and training-serving skew

The offline and online paths must agree on image decoding/color mode, resize and crop policy, normalization, model checkpoint and revision, pooling method, vector dimension, L2 normalization, and feature/model version. A mismatch can produce vectors that are numerically valid but semantically incompatible. For example, a training pipeline may use the CLS token from one ViT checkpoint while the serving endpoint uses a different checkpoint or mean-pools patch tokens. The resulting retrieval scores are unreliable even if the API returns quickly.

The prototype stores `model_version` and `dimension` with each feature, and the API reports its active model version. Separate databases are recommended for incompatible embedding versions. A production rollout should build a new index, evaluate it, then atomically switch traffic or dual-write during migration. Feast-style definitions centralize schema and feature transformation logic; point-in-time joins prevent training data from using feature values that were not available at the prediction timestamp.

## Freshness and SLA

The target freshness SLA is 24 hours for image embeddings. The store records `updated_at`; an embedding becomes stale when its age exceeds the configured SLA. Embeddings become stale when the source image changes, product metadata changes in a way that affects embedding input, a new model/preprocessing version is deployed, or a catalog item is reactivated after its source was modified. A new model version makes old vectors incompatible even if the image itself has not changed, so model-version migration should be treated as a rebuild event rather than ordinary age-based refresh.

A scheduled job should compare catalog `image_updated_at` and `embedding_updated_at`, enqueue changed products, recompute features, update the online store and vector index, and alert when the stale fraction or oldest feature exceeds the SLA. For model changes, use versioned feature names and rebuild/validate the full catalog. The UI and API expose total feature count, stale count, model versions and lookup timings.

## Computer vision rationale

CNNs use local convolution filters and shared weights to learn edges, textures, shapes, and progressively higher-level patterns. Transfer learning reuses a pretrained ResNet50 backbone and trains a new classifier head on fashion categories. This is useful when labeled data is limited and provides a meaningful CNN course outcome. Its classification output is not automatically a high-quality similarity embedding; retrieval would require a suitable penultimate-layer representation and metric-learning or retrieval evaluation.

A Vision Transformer divides an image into fixed-size patches, linearly projects each patch into an embedding, adds positional information, and processes the sequence with self-attention and feed-forward blocks. Self-attention allows each patch token to incorporate context from other regions, helping represent global garment relationships. The CLS token provides a compact image representation in this implementation. The same pretrained model and processor are used for catalog and query images.

## Evaluation and results

The project evaluates image retrieval using category-based relevance labels. Products belonging to the same master category as the query product are considered relevant, while the query product itself is excluded. This provides a reproducible evaluation method, although category agreement does not necessarily indicate exact visual similarity.

### Experiment 1: Histogram demo baseline

The initial demonstration used 12 generated demo images and a lightweight histogram descriptor with 144-dimensional embeddings.

- Recall@1: 0.2500
- Recall@5: 0.5167
- Recall@10: 0.8229
- Online lookup latency p50: 0.231 ms
- Online lookup latency p95: 0.419 ms
- Stale features: 0 out of 12

These measurements represent the demonstration baseline and are not semantic ViT retrieval results.

### Experiment 2: ViT-based fashion retrieval

The main experiment used a 500-product subset of the Fashion Product Images Small dataset. A pretrained Vision Transformer, `google/vit-base-patch16-224-in21k`, generated normalized 768-dimensional CLS-token embeddings. The same model and preprocessing pipeline were used for catalog indexing and online query images.

The evaluation used 30 deterministically selected, category-stratified queries with random seed 42. Six categories were represented equally, with five queries each: Accessories, Apparel, Footwear, Free Items, Personal Care and Sporting Goods. Home was excluded because it contained only one indexed product.

**Retrieval metrics:**

| Metric | Result |
|---|---:|
| Recall@1 | 0.0134 |
| Recall@5 | 0.0663 |
| Recall@10 | 0.1282 |
| Precision@1 | 0.8000 |
| Precision@5 | 0.8000 |
| Precision@10 | 0.7867 |

**Online lookup performance:**

| Measurement | Result |
|---|---:|
| p50 lookup latency | 2.544 ms |
| p95 lookup latency | 3.604 ms |
| Mean lookup latency | 2.712 ms |
| Indexed products | 500 |
| Embedding dimensions | 768 |
| Stale embeddings | 0 |
| Freshness SLA | 24 hours |

A live image-search test separately recorded 1,755.14 ms for image embedding and 6.55 ms for online lookup. These are individual observed measurements, not repeated percentile benchmarks.

The retrieval metrics use same-category products as weak relevance labels. Precision@5 of 0.8000 indicates that, on average, four of the five retrieved positions matched the query's master category. It does not establish 80% human-judged visual accuracy. Recall is lower because the relevance set includes all other products in the query's category, many of which may not be visually similar.

The standalone ViT benchmark above and the shared-query model comparison use different measurement runs. The shared-query comparison is described in Experiment 3 below. Both models use the same 30 query product IDs and category relevance definition, but each model uses its own correctly dimensioned query embeddings. The experiments use a 500-product subset rather than the complete source dataset.

Lookup latency measures database search only and excludes image upload, preprocessing and model inference. A larger-scale evaluation should include repeated end-to-end measurements, held-out query images and human-judged visual relevance.

The detailed measurements and evaluation methodology are preserved in `reports/benchmark_results.txt`.

### Experiment 3: ResNet50 transfer learning and shared-query comparison

A pretrained ResNet50 model with ImageNet V2 weights was used for a
transfer-learning classification experiment. The convolutional backbone
was frozen, and a new fully connected classification head was trained
using the fashion product categories. The dataset contained 500 products;
the singleton Home category was excluded from classification, leaving
499 samples across six classes. A deterministic split produced 399
training images and 100 validation images. Training ran for three epochs
on the Apple MPS device with a batch size of eight.

**Classification results:**

| Epoch | Training accuracy | Validation accuracy | Validation macro F1 |
|---:|---:|---:|---:|
| 1 | 0.6842 | 0.8400 | 0.8105 |
| 2 | 0.8521 | 0.8800 | 0.8497 |
| 3 | 0.8997 | 0.9000 | 0.8870 |

The final validation accuracy was 90.00%, with a macro F1 score of
0.8870. The model's frozen ResNet50 backbone was also used to extract
2048-dimensional global-average-pooling embeddings for all 500 products.
Embedding extraction took 6.501 seconds in this run, averaging 13.002 ms
per image. These embeddings were stored separately in
`data/feature_store_cnn.db`.

**Shared-query retrieval comparison:**

ViT and ResNet50 were evaluated on the same 30 deterministically selected
query product IDs (seed 42). Each model used its own query embeddings:
768 dimensions for ViT and 2048 dimensions for ResNet50. Relevance was
defined as matching the query product's master category, excluding the
query product itself.

| Metric | ViT (768-D) | ResNet50 (2048-D) |
|---|---:|---:|
| Recall@1 | 0.0134 | 0.0135 |
| Recall@5 | 0.0663 | 0.0659 |
| Recall@10 | 0.1282 | 0.1263 |
| Precision@1 | 0.8000 | 0.8000 |
| Precision@5 | 0.8000 | 0.8000 |
| Precision@10 | 0.7867 | 0.7733 |
| Lookup p50 | 3.836 ms | 3.498 ms |
| Lookup p95 | 16.751 ms | 5.311 ms |
| Lookup mean | 6.467 ms | 3.774 ms |

The retrieval results are close. ViT is marginally higher on Recall@5,
Recall@10 and Precision@10, while ResNet50 had lower measured SQLite
lookup latency in this run. These latency measurements cover feature-store
lookup only; they exclude image preprocessing and embedding inference.
Latency can vary between runs and should not be interpreted as a
guaranteed performance advantage.

The classification results and retrieval results measure different
tasks. The 90% classification accuracy measures category prediction on
the held-out validation split; it does not mean 90% visual-search
accuracy. Category-based retrieval relevance is a weak proxy and does
not replace human-judged visual similarity.

**Limitations:** the dataset is small; the ResNet50 backbone remained
frozen; training lasted only three epochs; the evaluation uses only
30 shared queries; and no human-judged relevance study or repeated
end-to-end latency benchmark was performed.

Detailed CNN measurements are available in
`reports/cnn_transfer_experiment.md` and
`reports/cnn_transfer_experiment.json`.

## Official course-outcome mapping

The official Semester VII CO1–CO5 descriptions for both Applied Data Science & Emerging Technologies and Feature Engineering & MLOps are mapped in `reports/course_outcome_mapping.md`. The mapping identifies demonstrated, partially demonstrated and currently unsupported outcomes based on the actual files and measurements in this submission. It does not claim that every syllabus outcome has been fully attained.

The main working solution is ViT-based retrieval over 500 fashion products, supported by a SQLite feature store, FastAPI and Streamlit. A separate ResNet50 transfer-learning experiment is also completed: its classifier achieved 90.00% validation accuracy and 0.8870 macro F1, and its 2048-dimensional embeddings were evaluated against ViT using the same 30 query product IDs. The Feast repository remains an architecture skeleton rather than a production Feast deployment. Category-based relevance is a weak proxy for visual similarity.
