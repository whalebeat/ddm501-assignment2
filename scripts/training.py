"""
============================================
TRAIN & REGISTER MODEL TO MLFLOW
============================================

This script:
1. Trains multiple models with different hyperparameters
2. Logs all runs to MLFlow
3. Selects the best model prioritizing Recall then F1 Score
4. Registers and promotes the best model to Production
"""
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import numpy as np
import os
from data_loader import load_cwru_data
from feature_engineering import transform_dataset

# ============================================
# CONFIGURATION
# ============================================

MLFLOW_TRACKING_URI = 'http://localhost:5000'
MODEL_NAME = "bearing_fault_model"
EXPERIMENT_NAME = "cwru_experiment"

# Best model selection weights — recall is prioritized over F1
# composite_score = RECALL_WEIGHT * recall + F1_WEIGHT * f1 + ACCURACY_WEIGHT * accuracy
RECALL_WEIGHT    = 0.50
F1_WEIGHT        = 0.35
ACCURACY_WEIGHT  = 0.15

# Configure MinIO S3 for artifacts
os.environ['MLFLOW_S3_ENDPOINT_URL'] = 'http://localhost:9000'
os.environ['AWS_ACCESS_KEY_ID'] = 'minio'
os.environ['AWS_SECRET_ACCESS_KEY'] = 'minio123'
os.environ['MLFLOW_S3_IGNORE_TLS'] = 'true'

print(f"🔧 MLFlow Tracking URI: {MLFLOW_TRACKING_URI}")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# ============================================
# LOAD DATA
# ============================================

print("📊 Loading CWRU dataset...")

X_raw, y = load_cwru_data("data/cwru")
X = transform_dataset(X_raw)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"   Training samples: {len(X_train)}")
print(f"   Test samples:     {len(X_test)}")

# ============================================
# HYPERPARAMETER SEARCH SPACE
# ============================================

SEARCH_SPACE = [
    {'n_estimators':  50, 'max_depth':  5, 'min_samples_split': 2},
    {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 2},
    {'n_estimators': 200, 'max_depth': 10, 'min_samples_split': 2},
    {'n_estimators': 100, 'max_depth': 20, 'min_samples_split': 5},
    {'n_estimators': 200, 'max_depth': 20, 'min_samples_split': 5},
]

# ============================================
# TRAIN ALL CANDIDATE MODELS
# ============================================

print("\n🎯 Training candidate models...")

mlflow.set_experiment(EXPERIMENT_NAME)
print(f"   Experiment: {EXPERIMENT_NAME}")

# Each entry: {run_id, version (after registration), composite_score, recall, f1, metrics}
run_records = []

for hp in SEARCH_SPACE:
    n  = hp['n_estimators']
    d  = hp['max_depth']
    ms = hp['min_samples_split']
    run_name = f"RF_n{n}_d{d}_ms{ms}"

    with mlflow.start_run(run_name=run_name) as run:

        # ── Train ──────────────────────────────────────────────────────────────
        model = RandomForestClassifier(
            n_estimators=n,
            max_depth=d,
            min_samples_split=ms,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)

        # ── Evaluate ───────────────────────────────────────────────────────────
        y_pred = model.predict(X_test)

        accuracy  = accuracy_score(y_test, y_pred)
        f1        = f1_score(y_test, y_pred, average='macro', zero_division=0)
        precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_test, y_pred, average="macro", zero_division=0)

        # Composite score that prioritises recall, then F1
        composite_score = (
            RECALL_WEIGHT   * recall +
            F1_WEIGHT       * f1 +
            ACCURACY_WEIGHT * accuracy
        )

        print(f"\n   [{run_name}]")
        print(f"     Recall:    {recall:.4f}   (weight {RECALL_WEIGHT})")
        print(f"     F1 Score:  {f1:.4f}   (weight {F1_WEIGHT})")
        print(f"     Accuracy:  {accuracy:.4f}   (weight {ACCURACY_WEIGHT})")
        print(f"     Precision: {precision:.4f}")
        print(f"     ➡ Composite Score: {composite_score:.4f}")

        # ── Log to MLFlow ──────────────────────────────────────────────────────
        mlflow.log_params({
            'n_estimators':     n,
            'max_depth':        d,
            'min_samples_split': ms,
            'random_state':     42,
        })
        mlflow.log_metrics({
            'accuracy':         accuracy,
            'f1_score':         f1,
            'precision':        precision,
            'recall':           recall,
            'composite_score':  composite_score,
        })

        mlflow.sklearn.log_model(sk_model=model, artifact_path="model")

        run_records.append({
            'run_id':          run.info.run_id,
            'run_name':        run_name,
            'recall':          recall,
            'f1':              f1,
            'accuracy':        accuracy,
            'precision':       precision,
            'composite_score': composite_score,
        })

# ============================================
# BEST MODEL SELECTION
# ============================================

print("\n" + "="*50)
print("🏆 BEST MODEL SELECTION")
print("="*50)
print(f"   Strategy: composite_score = "
      f"{RECALL_WEIGHT}×recall + {F1_WEIGHT}×f1 + {ACCURACY_WEIGHT}×accuracy")
print()

# Sort by composite score (desc); break ties by recall then f1
run_records.sort(
    key=lambda r: (r['composite_score'], r['recall'], r['f1']),
    reverse=True
)

print("   Ranking of all candidate runs:")
for rank, rec in enumerate(run_records, start=1):
    marker = "👑" if rank == 1 else f"  {rank}."
    print(f"   {marker} [{rec['run_name']}]  "
          f"score={rec['composite_score']:.4f}  "
          f"recall={rec['recall']:.4f}  "
          f"f1={rec['f1']:.4f}  "
          f"acc={rec['accuracy']:.4f}")

best = run_records[0]
print(f"\n   ✅ Best model: [{best['run_name']}]")
print(f"      Recall:           {best['recall']:.4f}")
print(f"      F1 Score:         {best['f1']:.4f}")
print(f"      Accuracy:         {best['accuracy']:.4f}")
print(f"      Precision:        {best['precision']:.4f}")
print(f"      Composite Score:  {best['composite_score']:.4f}")

print("\n📦 Registering BEST model only...")

model_uri = f"runs:/{best['run_id']}/model"

model_version = mlflow.register_model(model_uri, MODEL_NAME)
best['version'] = model_version.version
print(f"✅ Registered model version: {model_version.version}")

# ============================================
# AUTO-PROMOTE BEST MODEL TO PRODUCTION
# ============================================

print("\n🚀 Promoting best model to Production stage...")

client = mlflow.tracking.MlflowClient()

# Archive every existing Production version first, then promote the winner
client.transition_model_version_stage(
    name=MODEL_NAME,
    version=best['version'],
    stage="Production",
    archive_existing_versions=True   # demotes any previous Production versions
)

print(f"\n✅ Model promoted to Production!")
print(f"   Model:            {MODEL_NAME}")
print(f"   Version:          {best['version']}")
print(f"   Stage:            Production")
print(f"   Run:              {best['run_name']}  (run_id={best['run_id']})")

# Tag the winning version so it's easy to filter in the UI
client.set_model_version_tag(
    name=MODEL_NAME,
    version=best['version'],
    key="promoted_by",
    value="auto_selection"
)
client.set_model_version_tag(
    name=MODEL_NAME,
    version=best['version'],
    key="selection_priority",
    value="recall_f1"
)
client.set_model_version_tag(
    name=MODEL_NAME,
    version=best['version'],
    key="composite_score",
    value=f"{best['composite_score']:.4f}"
)

# ============================================
# SUMMARY
# ============================================

print("\n" + "="*50)
print("✅ SETUP COMPLETE!")
print("="*50)
print(f"\n📋 Next steps:")
print(f"   1. Start API:        docker-compose up -d api")
print(f"   2. Health check:     curl http://localhost:8000/health")
print(f"   3. Make prediction:  curl -X POST http://localhost:8000/predict \\")
print(f"      -H 'Content-Type: application/json' \\")
print(f"      -d '{{\"features\": {X_test[0].tolist()}}}'")
print(f"   4. View metrics:     http://localhost:8000/metrics")
print(f"   5. View Grafana:     http://localhost:3000")
print(f"   6. View MLFlow:      http://localhost:5000")
print()
