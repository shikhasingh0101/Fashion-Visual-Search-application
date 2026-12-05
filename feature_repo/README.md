# Feast architecture study

This folder contains a Feast repository skeleton illustrating a shared feature contract. The main runnable prototype uses SQLite directly so it can run on a laptop without a Feast service. To experiment with Feast, install the optional Feast dependency, generate an event-timestamped parquet source at `data/processed/embedding_features.parquet`, then run `feast apply` from this directory. Validate the current Feast API version and adjust imports if needed; Feast releases can change Python schema APIs.

Production recommendation: use Feast for feature definitions, historical retrieval and online materialization; use a vector index (FAISS/Qdrant/Milvus/pgvector) for ANN similarity at catalog scale. Feast is the feature consistency layer, not necessarily the vector-search engine.
