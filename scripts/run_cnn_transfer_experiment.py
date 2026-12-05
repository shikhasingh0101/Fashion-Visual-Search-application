"""Reproducible ResNet50 transfer-learning and ViT retrieval comparison."""

import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from src.store import FeatureStore
from src.evaluate import select_stratified_queries


SEED = 42
DATA_CSV = Path("data/subset_500/styles.csv")
IMAGE_DIR = Path("data/subset_500/images")
CNN_DB = Path("data/feature_store_cnn.db")
CHECKPOINT = Path("models/resnet50-fashion-classifier.pt")
REPORT_JSON = Path("reports/cnn_transfer_experiment.json")
REPORT_MD = Path("reports/cnn_transfer_experiment.md")

BATCH_SIZE = 8
EPOCHS = 3
KS = (1, 5, 10)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FashionDataset(Dataset):
    def __init__(self, frame, transform, class_to_idx, return_label=True):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.class_to_idx = class_to_idx
        self.return_label = return_label

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image_path = IMAGE_DIR / f"{row['id']}.jpg"

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        if self.return_label:
            label = self.class_to_idx[row["masterCategory"]]
        else:
            label = 0

        return image, label


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


def evaluate_retrieval(store, query_rows, all_rows):
    recall = {k: [] for k in KS}
    precision = {k: [] for k in KS}
    latencies = []

    for query in query_rows:
        vector = np.frombuffer(query["embedding"], dtype=np.float32)

        start = time.perf_counter()
        results = store.search(vector, max(KS) + 1)
        latencies.append((time.perf_counter() - start) * 1000)

        ranked = [
            result["product_id"]
            for result in results
            if result["product_id"] != query["product_id"]
        ]

        relevant = {
            row["product_id"]
            for row in all_rows
            if str(row.get("category") or "Unknown")
            == str(query.get("category") or "Unknown")
            and row["product_id"] != query["product_id"]
        }

        for k in KS:
            top_k = ranked[:k]
            hits = len(set(top_k) & relevant)

            recall[k].append(
                hits / len(relevant) if relevant else 0.0
            )
            precision[k].append(
                hits / min(k, len(ranked)) if ranked else 0.0
            )

    return {
        "recall": {
            f"Recall@{k}": round(float(np.mean(recall[k])), 6)
            for k in KS
        },
        "precision": {
            f"Precision@{k}": round(float(np.mean(precision[k])), 6)
            for k in KS
        },
        "lookup_latency_ms": {
            "p50": round(float(np.percentile(latencies, 50)), 3),
            "p95": round(float(np.percentile(latencies, 95)), 3),
            "mean": round(float(np.mean(latencies)), 3),
        },
    }


def main():
    set_seed(SEED)

    print("===== CNN TRANSFER-LEARNING EXPERIMENT =====")

    if not DATA_CSV.is_file():
        raise FileNotFoundError(DATA_CSV)

    frame = pd.read_csv(DATA_CSV)
    frame["id"] = frame["id"].astype(str)
    frame["masterCategory"] = frame["masterCategory"].fillna("Unknown")

    if frame["id"].duplicated().any():
        raise ValueError("Duplicate product IDs found.")

    missing = [
        pid for pid in frame["id"]
        if not (IMAGE_DIR / f"{pid}.jpg").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} product images missing: {missing[:10]}"
        )

    print("Dataset products:", len(frame))
    print("All product images verified.")

    # Exclude categories with fewer than two products from classification.
    category_counts = frame["masterCategory"].value_counts()
    eligible_categories = category_counts[category_counts >= 2].index
    classification_frame = frame[
        frame["masterCategory"].isin(eligible_categories)
    ].copy()

    classes = sorted(classification_frame["masterCategory"].unique())
    class_to_idx = {name: index for index, name in enumerate(classes)}

    print("Classification products:", len(classification_frame))
    print("Classes:", classes)
    print("Excluded categories:", [
        name for name in category_counts.index
        if name not in eligible_categories
    ])

    indices = np.arange(len(classification_frame))
    labels = classification_frame["masterCategory"].map(
        class_to_idx
    ).to_numpy()

    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=SEED,
        stratify=labels,
    )

    train_frame = classification_frame.iloc[train_indices].copy()
    val_frame = classification_frame.iloc[val_indices].copy()

    print("Training images:", len(train_frame))
    print("Validation images:", len(val_frame))

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = FashionDataset(
        train_frame, train_transform, class_to_idx
    )
    val_ds = FashionDataset(
        val_frame, eval_transform, class_to_idx
    )

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print("Training device:", device)

    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)

    # Freeze the ImageNet backbone; train only the new classifier head.
    for parameter in model.parameters():
        parameter.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.fc.parameters(), lr=0.001
    )
    criterion = nn.CrossEntropyLoss()

    history = []

    for epoch in range(EPOCHS):
        model.eval()
        model.fc.train()

        train_loss = 0.0
        train_predictions = []
        train_targets = []

        start_epoch = time.perf_counter()

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(targets)
            train_predictions.extend(
                logits.argmax(dim=1).detach().cpu().tolist()
            )
            train_targets.extend(targets.cpu().tolist())

        synchronize(device)

        train_accuracy = accuracy_score(
            train_targets, train_predictions
        )

        # Validation
        model.eval()
        val_predictions = []
        val_targets = []
        val_loss = 0.0

        with torch.inference_mode():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)

                logits = model(images)
                loss = criterion(logits, targets)

                val_loss += loss.item() * len(targets)
                val_predictions.extend(
                    logits.argmax(dim=1).cpu().tolist()
                )
                val_targets.extend(targets.cpu().tolist())

        synchronize(device)

        val_accuracy = accuracy_score(
            val_targets, val_predictions
        )
        val_macro_f1 = f1_score(
            val_targets, val_predictions,
            average="macro", zero_division=0
        )

        epoch_seconds = time.perf_counter() - start_epoch

        record = {
            "epoch": epoch + 1,
            "train_loss": round(
                train_loss / len(train_ds), 6
            ),
            "train_accuracy": round(
                float(train_accuracy), 6
            ),
            "validation_loss": round(
                val_loss / len(val_ds), 6
            ),
            "validation_accuracy": round(
                float(val_accuracy), 6
            ),
            "validation_macro_f1": round(
                float(val_macro_f1), 6
            ),
            "duration_seconds": round(epoch_seconds, 2),
        }
        history.append(record)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"train_loss={record['train_loss']:.4f} | "
            f"train_acc={record['train_accuracy']:.4f} | "
            f"val_acc={record['validation_accuracy']:.4f} | "
            f"val_macro_f1={record['validation_macro_f1']:.4f} | "
            f"time={epoch_seconds:.1f}s"
        )

    val_report = classification_report(
        val_targets,
        val_predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "state_dict": model.state_dict(),
        "classes": classes,
        "class_to_idx": class_to_idx,
        "architecture": "ResNet50",
        "weights": "ResNet50_Weights.DEFAULT",
        "seed": SEED,
        "epochs": EPOCHS,
    }, CHECKPOINT)

    print("Classifier checkpoint saved:", CHECKPOINT)

    # Replace the classifier head with identity to expose 2048-D features.
    model.fc = nn.Identity()
    model.eval()

    all_ds = FashionDataset(
        frame, eval_transform, class_to_idx, return_label=False
    )
    all_loader = DataLoader(
        all_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )

    embeddings = {}
    batch_durations = []
    extraction_start = time.perf_counter()

    with torch.inference_mode():
        for batch_number, (images, _) in enumerate(all_loader):
            images = images.to(device)

            synchronize(device)
            batch_start = time.perf_counter()

            vectors = model(images)
            vectors = nn.functional.normalize(
                vectors, p=2, dim=1
            )

            synchronize(device)
            batch_durations.append(
                time.perf_counter() - batch_start
            )

            vectors = vectors.cpu().numpy()

            start_index = batch_number * BATCH_SIZE
            batch_frame = frame.iloc[
                start_index:start_index + len(vectors)
            ]

            for (_, row), vector in zip(
                batch_frame.iterrows(), vectors
            ):
                embeddings[row["id"]] = vector.astype(
                    np.float32
                )

    extraction_seconds = time.perf_counter() - extraction_start

    print("CNN embeddings extracted:", len(embeddings))
    print("Embedding dimension:", len(next(iter(embeddings.values()))))

    # Rebuild only the dedicated CNN database.
    if CNN_DB.exists():
        CNN_DB.unlink()

    cnn_store = FeatureStore(
        CNN_DB, freshness_sla_hours=24
    )

    model_version = "resnet50-imagenet1k-v2:avgpool-v1"

    for _, row in frame.iterrows():
        product_id = row["id"]
        cnn_store.upsert(
            product_id=product_id,
            title=str(row["productDisplayName"]),
            category=str(row["masterCategory"]),
            image_path=str(IMAGE_DIR / f"{product_id}.jpg"),
            vector=embeddings[product_id],
            model_version=model_version,
            source_version="fashion-subset-500-v1",
            metadata={
                "gender": str(row["gender"]),
                "article_type": str(row["articleType"]),
                "embedding_method": "ResNet50 global average pooling",
            },
        )

    print("CNN feature database created:", CNN_DB)
    print("CNN feature-store stats:", cnn_store.stats())

    # Select exactly the same deterministic query products from ViT.
    vit_store = FeatureStore("data/feature_store_vit.db")
    vit_rows = vit_store.all()

    query_rows, all_groups = select_stratified_queries(
        vit_rows, query_limit=30, seed=SEED
    )

    cnn_rows = cnn_store.all()

    print("Shared evaluation queries:", len(query_rows))

    # Each model must use its own query embedding dimensions.
    # The shared query IDs ensure an identical evaluation sample.
    vit_metrics = evaluate_retrieval(
        vit_store, query_rows, vit_rows
    )

    cnn_rows_by_id = {
        row["product_id"]: row for row in cnn_rows
    }
    cnn_query_rows = [
        cnn_rows_by_id[row["product_id"]]
        for row in query_rows
    ]

    cnn_metrics = evaluate_retrieval(
        cnn_store, cnn_query_rows, cnn_rows
    )

    query_ids = [row["product_id"] for row in query_rows]

    report = {
        "experiment": "ResNet50 transfer learning and visual retrieval",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "device": str(device),
        "architecture": "ResNet50",
        "pretrained_weights": "ImageNet ResNet50 V2",
        "backbone_training": "Frozen",
        "classifier_training": "New fully connected head",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "dataset": {
            "total_products": len(frame),
            "classification_products": len(classification_frame),
            "training_images": len(train_frame),
            "validation_images": len(val_frame),
            "embedding_products": len(embeddings),
            "classes": classes,
            "category_counts": {
                str(k): int(v)
                for k, v in category_counts.items()
            },
            "excluded_singleton_categories": [
                str(name) for name in category_counts.index
                if name not in eligible_categories
            ],
        },
        "classification": {
            "epoch_history": history,
            "validation_accuracy": round(
                float(accuracy_score(
                    val_targets, val_predictions
                )), 6
            ),
            "validation_macro_f1": round(
                float(f1_score(
                    val_targets, val_predictions,
                    average="macro", zero_division=0
                )), 6
            ),
            "per_class_report": val_report,
        },
        "embeddings": {
            "dimension": 2048,
            "count": len(embeddings),
            "extraction_seconds": round(
                extraction_seconds, 3
            ),
            "average_batch_forward_ms": round(
                float(np.mean(batch_durations) * 1000), 3
            ),
            "average_image_extraction_ms": round(
                extraction_seconds / len(embeddings) * 1000, 3
            ),
        },
        "retrieval_evaluation": {
            "query_count": len(query_rows),
            "seed": SEED,
            "query_ids": query_ids,
            "relevance": "Same masterCategory, excluding query product",
            "metrics": {
                "ViT": vit_metrics,
                "ResNet50_CNN": cnn_metrics,
            },
            "latency_note": (
                "SQLite feature-store lookup only; excludes image inference."
            ),
        },
        "artifacts": {
            "cnn_database": str(CNN_DB),
            "classifier_checkpoint": str(CHECKPOINT),
        },
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    lines = [
        "# ResNet50 Transfer-Learning Experiment",
        "",
        f"- Date (UTC): {report['timestamp_utc']}",
        f"- Device: {device}",
        f"- Architecture: ResNet50 with frozen ImageNet backbone",
        f"- Dataset: {len(frame)} products",
        f"- Classification split: {len(train_frame)} train / {len(val_frame)} validation",
        f"- CNN embeddings: {len(embeddings)} × 2048",
        "",
        "## Classification results",
        "",
        f"- Validation accuracy: {report['classification']['validation_accuracy']:.4f}",
        f"- Validation macro F1: {report['classification']['validation_macro_f1']:.4f}",
        "",
        "| Epoch | Train loss | Train accuracy | Validation accuracy | Validation macro F1 |",
        "|---:|---:|---:|---:|---:|",
    ]

    for item in history:
        lines.append(
            f"| {item['epoch']} | {item['train_loss']:.4f} | "
            f"{item['train_accuracy']:.4f} | "
            f"{item['validation_accuracy']:.4f} | "
            f"{item['validation_macro_f1']:.4f} |"
        )

    lines.extend([
        "",
        "## Retrieval comparison",
        "",
        "Both models were evaluated on the same deterministic query IDs, "
        "using the same category relevance definition.",
        "",
        "| Metric | ViT | ResNet50 CNN |",
        "|---|---:|---:|",
    ])

    for metric in ("recall", "precision"):
        for key in vit_metrics[metric]:
            lines.append(
                f"| {key} | {vit_metrics[metric][key]:.4f} | "
                f"{cnn_metrics[metric][key]:.4f} |"
            )

    for key in ("p50", "p95", "mean"):
        lines.append(
            f"| Lookup {key} (ms) | "
            f"{vit_metrics['lookup_latency_ms'][key]:.3f} | "
            f"{cnn_metrics['lookup_latency_ms'][key]:.3f} |"
        )

    lines.extend([
        "",
        "## Embedding extraction",
        "",
        f"- Embedding dimension: 2048",
        f"- Total products embedded: {len(embeddings)}",
        f"- Total extraction time: {extraction_seconds:.3f} seconds",
        f"- Average extraction time per image: "
        f"{extraction_seconds / len(embeddings) * 1000:.3f} ms",
        "",
        "## Methodology and limitations",
        "",
        "- The ResNet50 convolutional backbone remains frozen; only the classification head is trained.",
        "- Classification excludes categories with fewer than two examples; all 500 products receive embeddings.",
        "- Retrieval relevance is defined by master category, not human judgments.",
        "- Lookup latency measures SQLite retrieval only and excludes image embedding inference.",
        "- A small dataset and short training run limit generalization claims.",
        "",
        "## Generated artifacts",
        "",
        f"- CNN feature database: `{CNN_DB}`",
        f"- Classifier checkpoint: `{CHECKPOINT}`",
        f"- Machine-readable report: `{REPORT_JSON}`",
        "",
    ])

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")

    print("\n===== EXPERIMENT COMPLETE =====")
    print("Validation accuracy:", report["classification"]["validation_accuracy"])
    print("Validation macro F1:", report["classification"]["validation_macro_f1"])
    print("CNN report:", REPORT_MD)
    print("JSON report:", REPORT_JSON)
    print("\nRetrieval comparison:")
    print(json.dumps(
        report["retrieval_evaluation"]["metrics"],
        indent=2
    ))


if __name__ == "__main__":
    main()
