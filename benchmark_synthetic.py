
import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    make_scorer,
)

RANDOM_SEED = 42

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "synthetic_mood_data.csv"

FEATURES = [
    "age",
    "heart_rate_before",
    "stress_dass_before",
    "stress_watch_before",
]

MOODS = ["cheerful", "relaxing", "soothing"]

# Load synthetic dataset.
df = pd.read_csv(DATA_PATH)

assert set(FEATURES + ["mood", "synthetic"]).issubset(
    df.columns
)
assert df["synthetic"].eq(True).all()
assert not df.isna().any().any()
assert set(df["mood"]) == set(MOODS)

original_count = len(df)

# Remove identical feature vectors to prevent leakage.
# Remove all copies of vectors with conflicting labels.
label_counts = df.groupby(
    FEATURES, dropna=False
)["mood"].transform("nunique")

conflicting_count = int((label_counts > 1).sum())

df = df[label_counts == 1].copy()

df = df.drop_duplicates(
    subset=FEATURES
).reset_index(drop=True)

X = df[FEATURES]
y = df["mood"]

print("\n===== LARGE-SCALE SYNTHETIC BENCHMARK =====")

print(f"Original samples: {original_count}")
print(f"Conflicting-label rows removed: {conflicting_count}")
print(f"Total rows removed: {original_count - len(df)}")
print(f"Valid unique samples: {len(df)}")

print("\nClass distribution:")
print(y.value_counts().to_string())

# Reserve 20% for final holdout evaluation.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_SEED,
    stratify=y,
)

# Verify no identical feature vectors cross the split.
train_vectors = set(
    X_train.itertuples(index=False, name=None)
)

test_vectors = set(
    X_test.itertuples(index=False, name=None)
)

assert not train_vectors.intersection(test_vectors)

print("\n===== DATASET SPLIT =====")
print(f"Training samples: {len(X_train)}")
print(f"Holdout test samples: {len(X_test)}")

print("\nTraining class distribution:")
print(y_train.value_counts().to_string())

print("\nTest class distribution:")
print(y_test.value_counts().to_string())

print("\nPASS: No duplicate-input leakage")

models = {
    "Majority Class Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Gaussian Naive Bayes": GaussianNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_SEED,
        class_weight="balanced",
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=2,
        random_state=RANDOM_SEED,
        class_weight="balanced",
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    ),
}

# Cross-validation is performed only on training data.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_SEED,
)

scoring = {
    "accuracy": "accuracy",

    "precision": make_scorer(
        precision_score,
        average="macro",
        zero_division=0,
    ),

    "recall": make_scorer(
        recall_score,
        average="macro",
        zero_division=0,
    ),

    "f1": make_scorer(
        f1_score,
        average="macro",
        zero_division=0,
    ),
}

results = []
predictions = {}

for name, model in models.items():

    print(f"\nEvaluating: {name}")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", model),
    ])

    # Five-fold cross-validation on training data.
    cv_scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        error_score="raise",
    )

    # Train final model on the full training partition.
    start = time.perf_counter()

    pipeline.fit(X_train, y_train)

    training_ms = (
        time.perf_counter() - start
    ) * 1000

    # Evaluate on the untouched holdout partition.
    y_pred = pipeline.predict(X_test)

    predictions[name] = y_pred

    test_accuracy = accuracy_score(y_test, y_pred)

    test_precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    test_recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    test_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    # Single-sample inference latency.
    sample = X_test.iloc[[0]]

    for _ in range(10):
        pipeline.predict(sample)

    start = time.perf_counter()

    for _ in range(500):
        pipeline.predict(sample)

    inference_ms = (
        time.perf_counter() - start
    ) * 1000 / 500

    # Batch inference latency.
    start = time.perf_counter()

    for _ in range(20):
        pipeline.predict(X_test)

    batch_ms = (
        time.perf_counter() - start
    ) * 1000 / 20

    # Serialized model size, without writing to disk.
    model_size_kb = len(
        pickle.dumps(
            pipeline,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    ) / 1024

    results.append({
        "Model": name,

        "CV Accuracy (%)": round(
            np.mean(cv_scores["test_accuracy"]) * 100, 2
        ),

        "CV Accuracy SD (pp)": round(
            np.std(cv_scores["test_accuracy"]) * 100, 2
        ),

        "CV F1 (%)": round(
            np.mean(cv_scores["test_f1"]) * 100, 2
        ),

        "Test Accuracy (%)": round(
            test_accuracy * 100, 2
        ),

        "Test Precision (%)": round(
            test_precision * 100, 2
        ),

        "Test Recall (%)": round(
            test_recall * 100, 2
        ),

        "Test F1 (%)": round(
            test_f1 * 100, 2
        ),

        "Training (ms)": round(training_ms, 3),

        "Single Inference (ms)": round(
            inference_ms, 3
        ),

        "Batch Inference (ms)": round(
            batch_ms, 3
        ),

        "Model Size (KB)": round(model_size_kb, 2),
    })

    print(
        f"CV accuracy: "
        f"{np.mean(cv_scores['test_accuracy']) * 100:.2f}%"
    )

    print(
        f"Holdout accuracy: "
        f"{test_accuracy * 100:.2f}%"
    )

results_df = pd.DataFrame(results)

print("\n===== CLASSIFICATION PERFORMANCE =====")

performance_columns = [
    "Model",
    "CV Accuracy (%)",
    "CV Accuracy SD (pp)",
    "CV F1 (%)",
    "Test Accuracy (%)",
    "Test Precision (%)",
    "Test Recall (%)",
    "Test F1 (%)",
]

print(
    results_df[performance_columns]
    .to_string(index=False)
)

print("\n===== COMPUTATIONAL PERFORMANCE =====")

timing_columns = [
    "Model",
    "Training (ms)",
    "Single Inference (ms)",
    "Batch Inference (ms)",
    "Model Size (KB)",
]

print(
    results_df[timing_columns]
    .to_string(index=False)
)

# Detailed evaluation of the application's classifier.
rf_predictions = predictions["Random Forest"]

print("\n===== RANDOM FOREST CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_test,
        rf_predictions,
        labels=MOODS,
        digits=4,
        zero_division=0,
    )
)

matrix = confusion_matrix(
    y_test,
    rf_predictions,
    labels=MOODS,
)

matrix_df = pd.DataFrame(
    matrix,
    index=[f"Actual {m}" for m in MOODS],
    columns=[f"Predicted {m}" for m in MOODS],
)

print("\n===== RANDOM FOREST CONFUSION MATRIX =====")
print(matrix_df.to_string())

correct = int(np.trace(matrix))
incorrect = int(matrix.sum() - correct)

print(f"\nCorrect predictions: {correct}")
print(f"Incorrect predictions: {incorrect}")
print(f"Total test predictions: {matrix.sum()}")

# Save benchmark results for documentation and plotting.
output_dir = BASE_DIR / "docs" / "benchmarks"
output_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    output_dir / "synthetic_model_results.csv",
    index=False,
)

matrix_df.to_csv(
    output_dir / "random_forest_confusion_matrix.csv"
)

prediction_df = X_test.copy()

prediction_df["actual_mood"] = y_test.to_numpy()
prediction_df["predicted_mood"] = rf_predictions

prediction_df.to_csv(
    output_dir / "random_forest_predictions.csv",
    index=False,
)

print("\n===== EVALUATION METHODOLOGY =====")
print("Reproducible synthetic dataset")
print("Duplicate feature vectors removed")
print("80/20 stratified train-test split")
print("5-fold cross-validation on training data only")
print("Final evaluation on held-out test samples")
print("Macro-averaged precision, recall and F1-score")
print("Identical dataset partitions for all classifiers")
print("No hyperparameter tuning on holdout data")
print("Timing measured on the local machine")
print("Synthetic benchmark, not clinical validation")
print("No MongoDB databases or application models modified")

print(f"\nBenchmark results saved to: {output_dir}")

print("\n===== BENCHMARK COMPLETED =====")
