"""Embedding backends: pretrained ViT (production) and deterministic visual demo."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image

class EmbeddingModel:
    def __init__(self, backend: str = "histogram", model_name: str = "google/vit-base-patch16-224-in21k"):
        self.backend = backend.lower()
        self.model_name = model_name
        self.processor = self.model = None
        self.device = None
        if self.backend == "vit":
            try:
                import torch
                from transformers import AutoImageProcessor, ViTModel
                self.torch = torch
                self.device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
                self.processor = AutoImageProcessor.from_pretrained(model_name)
                self.model = ViTModel.from_pretrained(model_name)
                self.model.to(self.device)
                self.model.eval()
            except Exception as exc:
                raise RuntimeError("ViT backend requires torch + transformers and a downloaded model. Run with MODEL_BACKEND=vit.") from exc
        elif self.backend != "histogram":
            raise ValueError("MODEL_BACKEND must be 'vit' or 'histogram'")

    def embed_image(self, image: Image.Image) -> np.ndarray:
        image = image.convert("RGB")
        if self.backend == "vit":
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self.torch.inference_mode():
                output = self.model(**inputs).last_hidden_state[:, 0, :]
            vector = output[0].cpu().numpy().astype("float32")
        else:
            # Reproducible lightweight descriptor for quick demo/testing; not a semantic ViT.
            image = image.resize((64, 64))
            arr = np.asarray(image, dtype=np.float32) / 255.0
            features = []
            for channel in range(3):
                hist, _ = np.histogram(arr[:, :, channel], bins=32, range=(0, 1), density=True)
                features.extend(hist.astype(np.float32))
            # Spatial color grid preserves coarse garment color/layout information.
            for y in range(4):
                for x in range(4):
                    patch = arr[y*16:(y+1)*16, x*16:(x+1)*16]
                    features.extend(patch.mean(axis=(0, 1)))
        vector = np.asarray(vector if self.backend == "vit" else features, dtype=np.float32)
        norm = np.linalg.norm(vector)
        return vector / max(float(norm), 1e-12)

    def embed_path(self, path: str | Path) -> np.ndarray:
        with Image.open(path) as im:
            return self.embed_image(im)

    @property
    def version(self) -> str:
        if self.backend == "vit":
            return f"{self.model_name}:cls-v1"
        return "color-grid-histogram:demo-v1"
