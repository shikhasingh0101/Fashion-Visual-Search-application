from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from io import BytesIO
import os, time
from src.embedding import EmbeddingModel
from src.store import FeatureStore

DB=os.getenv("FEATURE_DB","data/feature_store.db")
BACKEND=os.getenv("MODEL_BACKEND","histogram")
SLA=int(os.getenv("FRESHNESS_SLA_HOURS","24"))
model=EmbeddingModel(BACKEND,os.getenv("VIT_MODEL","google/vit-base-patch16-224-in21k"))
store=FeatureStore(DB,SLA)
app=FastAPI(title="Fashion Visual Search Feature Store",version="1.0.0",description="ViT embeddings + online feature lookup")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])
@app.get("/health")
def health(): return {"status":"ok","backend":BACKEND,"model_version":model.version}
@app.get("/api/products")
def products(category:str|None=None,limit:int=Query(80,ge=1,le=500)):
    rows=store.all(category); return [{k:r[k] for k in ("product_id","title","category","image_path","model_version","updated_at")} for r in rows[:limit]]
@app.get("/api/features/stats")
def stats(): return store.stats()
@app.post("/api/search")
async def search(image:UploadFile=File(...),k:int=Query(8,ge=1,le=50),category:str|None=None):
    try:
        content=await image.read(); im=Image.open(BytesIO(content)).convert("RGB")
        t=time.perf_counter(); vector=model.embed_image(im); embedding_ms=(time.perf_counter()-t)*1000
        t=time.perf_counter(); results=store.search(vector,k,category); lookup_ms=(time.perf_counter()-t)*1000
        for r in results: r.pop("embedding",None); r.pop("metadata_json",None)
        return {"results":results,"embedding_ms":round(embedding_ms,2),"lookup_ms":round(lookup_ms,2),"model_version":model.version,"query_timestamp":time.time()}
    except Exception as exc: raise HTTPException(400,str(exc))
