# Visual Search Feature Store for Fashion

**A reproducible e-commerce visual-search prototype connecting Computer Vision and Feature Engineering & MLOps.**

## What is included

- Streamlit fashion discovery UI (`app/ui.py`) with image upload, category filter, result cards, latency display, feature health and project guide.
- FastAPI embedding/search service (`src/api.py`).
- Offline pipeline for the Fashion Product Images dataset (`src/pipeline.py`).
- Pretrained ViT CLS-token embedding backend (`src/embedding.py`, `MODEL_BACKEND=vit`).
- Lightweight deterministic color/spatial descriptor backend for a quick offline demo (`MODEL_BACKEND=histogram`). **This is a demo baseline, not a substitute for semantic ViT embeddings.**
- SQLite online feature store with model version, source version, timestamps, vector dimension, and freshness calculation (`src/store.py`).
- Feast repository skeleton (`feature_repo/`) for studying shared feature definitions and materialization.
- Completed ResNet50 transfer-learning experiment (`scripts/run_cnn_transfer_experiment.py`), including classifier validation, 2048-D embeddings and CNN retrieval evaluation.
- Recall@K / p50-p95 lookup latency / freshness evaluation (`src/evaluate.py`), tests, architecture report and viva questions.
- Generated 12-item demo catalog so the UI works without downloading the full dataset.

## Quick start (Python 3.10+)

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python scripts/create_demo_catalog.py
python -m scripts.index_demo
```

Start the API in terminal 1:

```bash
uvicorn src.api:app --reload --port 8000
```

Start the UI in terminal 2:

```bash
streamlit run app/ui.py
```

Open the local Streamlit URL printed in the terminal. The demo uses `MODEL_BACKEND=histogram` by default and does not need a model download.

## Run with pretrained ViT

The project includes a pre-indexed 500-product ViT feature store at `data/feature_store_vit.db` and its matching image subset at `data/subset_500/`. You can run the visual-search demo directly without downloading the original Kaggle dataset again.

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip install -r requirements-vision.txt
```

### 2. Start the ViT API

In terminal 1:

```bash
export MODEL_BACKEND=vit
export FEATURE_DB=data/feature_store_vit.db
export FRESHNESS_SLA_HOURS=24
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

### 3. Start the Streamlit UI

In terminal 2, activate the same virtual environment and run:

```bash
cd fashion_feature_store_project
source .venv/bin/activate
API_URL=http://localhost:8000 streamlit run app/ui.py
```

Open the local Streamlit URL printed in the terminal and upload a fashion image to search the indexed catalog.

### 4. Rebuild the ViT feature store

To regenerate the index from the included 500-product subset:

```bash
python3 -m src.pipeline \
  --csv data/subset_500/styles.csv \
  --images data/subset_500/images \
  --db data/feature_store_vit.db \
  --backend vit
```

The first run may download the pretrained model from Hugging Face and requires internet access.

**Important:** Use the same embedding backend and model version for indexing and online queries. Keep histogram and ViT embeddings in separate databases.

## Fashion Product Images dataset

Obtain the Fashion Product Images dataset from Kaggle (commonly distributed with `styles.csv` and an `images/` directory). Put files here:

```
data/raw/styles.csv
data/raw/images/10000.jpg
```

The pipeline reads `id`, `productDisplayName`, and `masterCategory` when available; it tolerates common alternate column names. Run a small trial first:

```bash
python -m src.pipeline --limit 500 --backend vit
```

Then run without `--limit` to index the full catalog. Raw dataset files are intentionally not bundled due to size and dataset licensing. Keep the original dataset attribution/license with any redistribution.

## Evaluation

```bash
python -m src.evaluate --db data/feature_store.db --backend histogram
# For a ViT index:
python -m src.evaluate --db data/feature_store_vit.db --backend vit
```

The evaluation defines a category-matched item as relevant, excludes the query product itself, reports Recall@1/5/10, p50 and p95 online lookup time, and stale feature count against the configured SLA. This is a **weak proxy label** for visual relevance; a stronger study should use curated human relevance judgments or product subcategory/style labels. Results depend on hardware, index size, model download/cache and catalog distribution. Run the command on your machine and copy its output into the report rather than treating demo measurements as production guarantees.

## Configuration

| Environment variable | Default | Meaning |
|---|---|---|
| `MODEL_BACKEND` | `histogram` | `histogram` demo descriptor or `vit` |
| `VIT_MODEL` | `google/vit-base-patch16-224-in21k` | Hugging Face checkpoint |
| `FEATURE_DB` | `data/feature_store.db` | SQLite online feature store |
| `FRESHNESS_SLA_HOURS` | `24` | Maximum age before embedding is stale |
| `API_URL` | `http://localhost:8000` | UI-to-API endpoint |

## API

- `GET /health` — backend and model version.
- `GET /api/products?category=Apparel&limit=80` — catalog metadata.
- `GET /api/features/stats` — feature count, stale count, versions and dimensions.
- `POST /api/search?k=8` — multipart image upload; returns matches, similarity, stale flag, embedding time and lookup time.

## Design notes

The prototype stores vectors in SQLite for portability and performs exact cosine similarity. This is suitable for a small classroom catalog; it is not the final architecture for millions of items. At scale, keep feature definitions and point-in-time training data in Feast, use an ANN vector database for nearest-neighbor search, and use a catalog database for product metadata. See `reports/integrated_report.md`.

## Reproducibility checklist

1. Record dataset release/date and image count.
2. Record checkpoint name/revision, image processor, pooling (CLS token), normalization and vector dimension.
3. Use the same transformation and checkpoint for offline catalog images and online query images.
4. Keep a separate index/database per embedding version; rebuild or dual-write during model migration.
5. Run `pytest -q`, then `python -m src.evaluate` and save stdout to `reports/benchmark_results.txt`.
6. Report p50/p95 on the same hardware, and separate embedding time from online lookup time.

## Project structure

```text
app/ui.py                       Streamlit UI
src/api.py                      FastAPI service
src/embedding.py                 ViT and demo embedding backends
src/pipeline.py                  Offline feature computation
src/store.py                     SQLite online feature store + freshness
src/evaluate.py                  Retrieval and latency evaluation
scripts/run_cnn_transfer_experiment.py  Completed ResNet50 training and retrieval experiment
feature_repo/                    Feast architecture skeleton
scripts/                          Demo catalog and indexing
reports/                          Integrated report and viva prep
```


## Submission evidence and scope

- Dataset EDA, missing-value checks, category/colour distributions and charts: `reports/eda_summary.md`.
- Official Semester VII course-outcome mapping for both subjects: `reports/course_outcome_mapping.md`.
- Integrated project report: `reports/Integrated_Project_Report.docx` and `reports/integrated_report.md`.
- Evaluation results and caveats: `reports/benchmark_results.txt`.

The runnable online feature store is SQLite. The Feast folder is an architecture and configuration study, not a production deployment. The primary interactive application uses ViT embeddings and data/feature_store_vit.db. A separate completed ResNet50 experiment is available through scripts/run_cnn_transfer_experiment.py. Its checkpoint is models/resnet50-fashion-classifier.pt and its 2048-dimensional embeddings are stored in data/feature_store_cnn.db. Results are in reports/cnn_transfer_experiment.md and reports/cnn_transfer_experiment.json. The CNN classifier achieved 90% validation accuracy and 0.8870 macro F1 on a 100-image validation split. These are classification metrics, not visual-search accuracy. CNN and ViT retrieval were compared using the same 30 query product IDs, with each model using its own embeddings. Category matching is a weak proxy for visual similarity. Lookup latency measures SQLite search only, not end-to-end request time. The CNN experiment is separate from the interactive ViT API/UI.

## CNN transfer-learning experiment

Reproduce the ResNet50 experiment using the included 500-product dataset:

Run: `python3 scripts/run_cnn_transfer_experiment.py`

The experiment trains a six-category classifier using a frozen ImageNet-pretrained ResNet50 backbone and a new classification head. It extracts normalized 2048-dimensional embeddings for all 500 products and creates a separate CNN SQLite feature database.

- Classifier checkpoint: `models/resnet50-fashion-classifier.pt`
- CNN feature database: `data/feature_store_cnn.db`
- Metrics: `reports/cnn_transfer_experiment.json`
- Experiment report: `reports/cnn_transfer_experiment.md`

The first run may download pretrained ResNet50 weights and requires internet access. The CNN experiment is separate from the interactive ViT API/UI.
