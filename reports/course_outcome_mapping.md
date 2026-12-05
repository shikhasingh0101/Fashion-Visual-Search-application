# Official course-outcome mapping — Visual Search Feature Store for Fashion

This mapping follows the Semester VII course-outcome descriptions supplied for the two subjects. Status is based on evidence included in this ZIP, not merely on topics discussed in the report.

## A. Applied Data Science & Emerging Technologies

| Official CO | Project evidence | Status |
|---|---|---|
| **CO1 — Understand** data types, data sources, data quality and EDA techniques. | Fashion Product Images CSV and images; 500-record subset; unique IDs, missing-value checks and category distributions in `eda_summary.md`. | **Demonstrated** |
| **CO2 — Analyse** datasets using EDA, visualization, correlation analysis and feature engineering. | Category and colour distributions with charts; ViT image feature extraction. A Pearson correlation matrix is not appropriate for the predominantly categorical metadata, and no numeric-feature correlation study is claimed. | **Partially demonstrated** |
| **CO3 — Apply** regression/classification models and evaluate performance using standard metrics. | Completed ResNet50 transfer-learning classification on six categories: 399 training and 100 validation images; validation accuracy 0.9000 and macro F1 0.8870. Retrieval is separately evaluated with Recall@K and Precision@K. No regression experiment is claimed. | **Demonstrated** |
| **CO4 — Evaluate** results using interpretability, business metrics and ethical considerations. | Retrieval metrics, lookup latency, freshness SLA, limitations, security/privacy considerations and deployment trade-offs. No formal SHAP/LIME or other model-interpretability experiment is included. | **Partially demonstrated** |
| **CO5 — Design and present** an end-to-end applied data science solution. | Dataset preparation, offline ViT feature generation, SQLite feature storage, FastAPI service, Streamlit interface and retrieval evaluation. | **Demonstrated** |

## B. Feature Engineering & MLOps

The supplied official CO descriptions for this subject are deep-learning outcomes. The project should not claim full attainment where the required experiment or evidence is absent.

| Official CO | Project evidence | Status |
|---|---|---|
| **CO1 — Understand** neural-network fundamentals, including perceptrons, activation functions, loss functions and gradient descent. | CNN/ResNet50 and ViT concepts are explained; the ResNet50 script defines a classifier head, cross-entropy loss and Adam optimizer. No separate fundamentals experiment is documented. | **Partially demonstrated** |
| **CO2 — Analyse** training dynamics, loss curves, gradient issues, overfitting and regularization. | Completed three-epoch ResNet50 training with recorded train loss, train accuracy, validation accuracy and macro F1 at each epoch. Gradient diagnostics, explicit overfitting analysis and a regularization comparison are not included. | **Partially demonstrated** |
| **CO3 — Analyse and compare** CNN, RNN and LSTM architectures based on accuracy, cost and suitability. | ResNet50 and ViT are discussed for image representation. No RNN/LSTM implementation or measured CNN/RNN/LSTM comparison is included. | **Partially demonstrated** |
| **CO4 — Evaluate** deep-learning models using optimization, hyperparameter tuning, transfer learning and validation strategies. | Completed ResNet50 transfer learning with a frozen ImageNet backbone, trained classifier head, three epochs and a 100-image validation set; validation accuracy 0.9000 and macro F1 0.8870. Shared-query retrieval comparison with ViT is documented. No systematic hyperparameter-tuning study is included. | **Partially demonstrated** |
| **CO5 — Design and develop** an end-to-end deep-learning solution integrating preprocessing, architecture, training, optimization and interpretation. | The working ViT retrieval path includes preprocessing, pretrained inference, feature storage, API/UI serving and retrieval evaluation. The separate ResNet50 experiment adds preprocessing, transfer learning, classifier training, validation and embedding extraction. Formal model interpretation and production integration of the CNN model are not included. | **Partially demonstrated** |

## C. Additional syllabus topics addressed

The Feature Engineering & MLOps session plan includes image features, feature pipelines, feature metadata, feature stores, offline/online architecture, training-serving skew, Feast, versioning, API deployment and monitoring. The project provides evidence through `src/embedding.py`, `src/pipeline.py`, `src/store.py`, `src/api.py`, `feature_repo/`, the README and the integrated report.

The Applied Data Science & Emerging Technologies session plan includes computer-vision fundamentals, CNNs, transfer learning, ViT, patch embeddings and self-attention. The project addresses these through the ViT embedding pipeline, ResNet50 transfer-learning script and computer-vision explanation.

## D. Viva-safe implementation boundaries

1. SQLite is the runnable lightweight online feature store in this prototype. The Feast repository is an architecture skeleton, not a production Feast deployment.
2. The 24-hour freshness check is age-based. Automatic source-change detection, event-driven recomputation and model-version invalidation are described as production extensions, not claimed as fully implemented.
3. The ResNet50 transfer-learning experiment has been completed. Its checkpoint, 500-product CNN feature database, training/validation metrics and shared-query retrieval comparison are generated artifacts. The CNN experiment is separate from the primary ViT API/UI serving path.
4. The primary measured computer-vision experiment is pretrained ViT embedding and similarity retrieval on 500 products.
5. Recall/Precision use same-master-category relevance as a weak proxy, not human-judged visual similarity.
