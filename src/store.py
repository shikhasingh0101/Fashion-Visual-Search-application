"""SQLite online feature store with freshness metadata and cosine lookup."""
from __future__ import annotations
import sqlite3, json, time
from pathlib import Path
import numpy as np

SCHEMA = '''CREATE TABLE IF NOT EXISTS product_features (
 product_id TEXT PRIMARY KEY, title TEXT NOT NULL, category TEXT, image_path TEXT,
 embedding BLOB NOT NULL, dimension INTEGER NOT NULL, model_version TEXT NOT NULL,
 created_at REAL NOT NULL, updated_at REAL NOT NULL, source_version TEXT,
 metadata_json TEXT NOT NULL DEFAULT '{}'
); CREATE INDEX IF NOT EXISTS idx_category ON product_features(category);'''

class FeatureStore:
    def __init__(self, db_path="data/feature_store.db", freshness_sla_hours=24):
        self.db_path = str(db_path); self.freshness_sla_hours = freshness_sla_hours
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con: con.executescript(SCHEMA)
    def connect(self):
        con = sqlite3.connect(self.db_path, timeout=30)
        con.row_factory = sqlite3.Row
        return con
    def upsert(self, product_id, title, category, image_path, vector, model_version, source_version="fashion-images-v1", metadata=None):
        now=time.time(); vec=np.asarray(vector,dtype=np.float32)
        with self.connect() as con:
            old=con.execute("SELECT created_at FROM product_features WHERE product_id=?",(str(product_id),)).fetchone()
            created=old[0] if old else now
            con.execute('''INSERT INTO product_features VALUES(?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(product_id) DO UPDATE SET title=excluded.title, category=excluded.category,
            image_path=excluded.image_path, embedding=excluded.embedding, dimension=excluded.dimension,
            model_version=excluded.model_version, updated_at=excluded.updated_at,
            source_version=excluded.source_version, metadata_json=excluded.metadata_json''',
            (str(product_id),title,category,image_path,vec.tobytes(),len(vec),model_version,created,now,source_version,json.dumps(metadata or {})))
    def get(self, product_id):
        with self.connect() as con: row=con.execute("SELECT * FROM product_features WHERE product_id=?",(str(product_id),)).fetchone()
        return dict(row) if row else None
    def all(self, category=None):
        with self.connect() as con:
            rows=con.execute("SELECT * FROM product_features"+(" WHERE category=?" if category else ""),((category,) if category else ())).fetchall()
        return [dict(r) for r in rows]
    def search(self, vector, k=8, category=None):
        q=np.asarray(vector,dtype=np.float32); q=q/max(float(np.linalg.norm(q)),1e-12)
        rows=self.all(category); scored=[]
        for row in rows:
            v=np.frombuffer(row['embedding'],dtype=np.float32)
            if v.shape != q.shape: continue
            score=float(np.dot(q,v)); age=max(0,time.time()-row['updated_at'])
            row.update(score=score,age_hours=age/3600,stale=age>self.freshness_sla_hours*3600)
            scored.append(row)
        return sorted(scored,key=lambda x:x['score'],reverse=True)[:max(1,int(k))]
    def stats(self):
        rows=self.all(); now=time.time()
        stale=sum(now-r['updated_at']>self.freshness_sla_hours*3600 for r in rows)
        versions={r['model_version'] for r in rows}
        return {"total_features":len(rows),"stale_features":stale,"freshness_sla_hours":self.freshness_sla_hours,
                "model_versions":sorted(versions),"dimension_counts":sorted({r['dimension'] for r in rows}),
                "last_updated":max((r['updated_at'] for r in rows),default=None)}
