from pathlib import Path
import csv
from src.embedding import EmbeddingModel
from src.store import FeatureStore
ROOT=Path(__file__).resolve().parents[1]; model=EmbeddingModel('histogram'); store=FeatureStore(ROOT/'data/feature_store.db')
with open(ROOT/'data/demo/demo_styles.csv',newline='',encoding='utf-8') as f:
 for row in csv.DictReader(f):
  path=ROOT/row['image_path']; vector=model.embed_path(path)
  store.upsert(row['id'],row['productDisplayName'],row['masterCategory'],str(path),vector,model.version,source_version='demo-catalog-v1')
print(store.stats())
