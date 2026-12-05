"""Offline feature generation for Fashion Product Images (styles.csv + images)."""
import argparse, csv, json
from pathlib import Path
from PIL import Image
from src.embedding import EmbeddingModel
from src.store import FeatureStore

def find_image(image_id, image_root):
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        p=Path(image_root)/f"{image_id}{ext}"
        if p.exists(): return p
    return None

def run(csv_path, image_root, db_path, backend="vit", limit=None):
    model=EmbeddingModel(backend=backend); store=FeatureStore(db_path)
    processed=skipped=0
    with open(csv_path, newline='', encoding='utf-8', errors='replace') as f:
        reader=csv.DictReader(f)
        for row in reader:
            image_id=str(row.get("id", row.get("product_id", ""))).strip()
            if not image_id: skipped+=1; continue
            image_path=find_image(image_id,image_root)
            if not image_path: skipped+=1; continue
            try:
                vector=model.embed_path(image_path)
                title=" ".join(str(row.get(k,"")) for k in ("productDisplayName","product_name","title") if row.get(k)) or f"Fashion item {image_id}"
                category=str(row.get("masterCategory",row.get("category","Unknown")))
                store.upsert(image_id,title,category,str(image_path),vector,model.version,metadata=row)
                processed+=1
                if processed%100==0: print(f"Processed {processed} products")
                if limit and processed>=limit: break
            except Exception as exc:
                skipped+=1; print(f"Skip {image_id}: {exc}")
    print(json.dumps({"processed":processed,"skipped":skipped,"store":store.stats()},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--csv",default="data/raw/styles.csv"); p.add_argument("--images",default="data/raw/images"); p.add_argument("--db",default="data/feature_store.db"); p.add_argument("--backend",choices=["vit","histogram"],default="vit"); p.add_argument("--limit",type=int)
    a=p.parse_args(); run(a.csv,a.images,a.db,a.backend,a.limit)
