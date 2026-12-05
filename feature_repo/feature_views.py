"""Feast-style feature view contract; source data is produced by the offline pipeline."""
from datetime import timedelta
from feast import FeatureView, Field
from feast.types import Float32, String
from feast import FileSource
from entities import product
source = FileSource(name="fashion_embedding_source", path="../data/processed/embedding_features.parquet", timestamp_field="event_timestamp")
# ViT vectors are represented as one serialized vector in the lightweight demo.
product_embedding = FeatureView(name="product_embedding_v1", entities=[product], ttl=timedelta(hours=24),
    schema=[Field(name="embedding_json", dtype=String), Field(name="model_version", dtype=String),
            Field(name="category", dtype=String)], source=source, online=True, tags={"owner":"computer-vision","version":"v1"})
