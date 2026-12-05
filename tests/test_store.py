import numpy as np
from src.store import FeatureStore

def test_upsert_and_search(tmp_path):
 s=FeatureStore(tmp_path/'features.db'); v=np.array([1,0,0],dtype=np.float32)
 s.upsert('a','A','tops','a.jpg',v,'test-v1'); s.upsert('b','B','tops','b.jpg',np.array([0.9,.1,0],dtype=np.float32),'test-v1')
 results=s.search(v,k=2); assert results[0]['product_id']=='a'; assert len(results)==2
 assert s.stats()['total_features']==2
