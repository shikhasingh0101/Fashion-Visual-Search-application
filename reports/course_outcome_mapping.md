# Official course-outcome mapping — Visual Search Feature Store for Fashion

This mapping follows the Semester VII course-outcome descriptions supplied for the two subjects. Status is based on evidence included in this ZIP, not merely on topics discussed in the report.

## A. Applied Data Science & Emerging Technologies

| Official CO | Project evidence | Status |
|---|---|---|
| **CO1 — Understand** data types, data sources, data quality and EDA techniques. | Fashion Product Images CSV and images; 500-record subset; unique IDs, missing-value checks and category distributions in `eda_summary.md`. | **Demonstrated** |
| **CO2 — Analyse** datasets using EDA, visualization, correlation analysis and feature engineering. | Category and colour distributions with charts; ViT image feature extraction. A Pearson correlation matrix is not appropriate for the predominantly categorical metadata, and no numeric-feature correlation study is claimed. | **Partially demonstrated** |
| **CO3 — Apply** regression/classification models and evaluate performance using standard metrics. | ResNet50 classification training script is included; retrieval is evaluated with Recall@K and Precision@K. No completed CNN training/validation results are bundled, and retrieval itself is not a regression task. | **Partially demonstrated** |
| **CO4 — Evaluate** results using interpretability, business metrics and ethical considerations. | Retrieval metrics, lookup latency, freshness SLA, limitations, security/privacy considerations and deployment trade-offs. No formal SHAP/LIME or other model-interpretability experiment is included. | **Partially demonstrated** |
| **CO5 — Design and present** an end-to-end applied data science solution. | Dataset preparation, offline ViT feature generation, SQLite feature storage, FastAPI service, Streamlit interface and retrieval evaluation. | **Demonstrated** |

## B. Feature Engineering & MLOps

The supplied official CO descriptions for this subject are deep-learning outcomes. The project should not claim full attainment where the required experiment or evidence is absent.

| Official CO | Project evidence | Status |
|---|---|---|
| **CO1 — Understand** neural-network fundamentals, including perceptrons, activation functions, loss functions and gradient descent. | CNN/ResNet50 and ViT concepts are explained; the ResNet50 script defines a classifier head, cross-entropy loss and Adam optimizer. No separate fundamentals experiment is documented. | **Partially demonstrated** |
| **CO2 — Analyse** training dynamics, loss curves, gradient issues, overfitting and regularization. | A CNN training script is included, but no completed run, training/validation curves, gradient diagnostics or regularization comparison is included. | **Not demonstrated by current results** |
| **CO3 — Analyse and compare** CNN, RNN and LSTM architectures based on accuracy, cost and suitability. | ResNet50 and ViT are discussed for image representation. No RNN/LSTM implementation or measured CNN/RNN/LSTM comparison is included. | **Partially demonstrated** |
| **CO4 — Evaluate** deep-learning models using optimization, hyperparameter tuning, transfer learning and validation strategies. | Pretrained ViT inference and a ResNet50 transfer-learning script are included. No completed hyperparameter study or measured CNN validation comparison is bundled. | **Partially demonstrated** |
| **CO5 — Design and develop** an end-to-end deep-learning solution integrating preprocessing, architecture, training, optimization and interpretation. | The working ViT retrieval path includes preprocessing, pretrained inference, feature storage, API/UI serving and retrieval evaluation. A completed model-training/optimization/interpretation experiment is not included. | **Partially demonstrated** |

## C. Additional syllabus topics addressed

The Feature Engineering & MLOps session plan includes image features, feature pipelines, feature metadata, feature stores, offline/online architecture, training-serving skew, Feast, versioning, API deployment and monitoring. The project provides evidence through `src/embedding.py`, `src/pipeline.py`, `src/store.py`, `src/api.py`, `feature_repo/`, the README and the integrated report.

The Applied Data Science & Emerging Technologies session plan includes computer-vision fundamentals, CNNs, transfer learning, ViT, patch embeddings and self-attention. The project addresses these through the ViT embedding pipeline, ResNet50 transfer-learning script and computer-vision explanation.

## D. Viva-safe implementation boundaries

1. SQLite is the runnable lightweight online feature store in this prototype. The Feast repository is an architecture skeleton, not a production Feast deployment.
2. The 24-hour freshness check is age-based. Automatic source-change detection, event-driven recomputation and model-version invalidation are described as production extensions, not claimed as fully implemented.
3. The CNN transfer-learning script is included, but no trained CNN checkpoint or measured training/validation results are included in this ZIP. Do not claim a completed CNN experiment.
4. The primary measured computer-vision experiment is pretrained ViT embedding and similarity retrieval on 500 products.
5. Recall/Precision use same-master-category relevance as a weak proxy, not human-judged visual similarity.
