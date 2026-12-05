
import time
import numpy as np
import pandas as pd

from pymongo import MongoClient
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
)
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
)
FEATURES = [
    "age",
    "heart_rate_before",
    "stress_dass_before",
    "stress_watch_before",
]

MOODS = ["relaxing", "cheerful", "soothing"]

client = MongoClient(
    "mongodb://127.0.0.1:27017/",
    serverSelectionTimeoutMS=2000,
)

try:
    records = list(
        client["music_feedback_test"]["feedbacks"].find(
            {},
            {
                "_id": 0,
                "mood": 1,
                **{feature: 1 for feature in FEATURES},
            },
        )
    )
finally:
    client.close()

df = pd.DataFrame(records)

df["mood"] = (
    df["mood"].astype(str).str.strip().str.lower()
)

df = df[df["mood"].isin(MOODS)].copy()

feature_ranges = {
    "age": (5, 120),
    "heart_rate_before": (1, 220),
    "stress_dass_before": (0, 42),
    "stress_watch_before": (0, 100),
}

for feature, (minimum, maximum) in feature_ranges.items():
    df[feature] = pd.to_numeric(
        df[feature], errors="coerce"
    )
    df[feature] = df[feature].where(
        df[feature].between(minimum, maximum)
    )

df = df.dropna(subset=FEATURES, how="all")

original_count = len(df)

# Reject conflicting labels for identical feature vectors.
label_counts = df.groupby(
    FEATURES, dropna=False
)["mood"].nunique()

if (label_counts > 1).any():
    raise ValueError(
        "Identical feature vectors have conflicting mood labels."
    )

df = df.drop_duplicates(
    subset=FEATURES
).reset_index(drop=True)

X = df[FEATURES]
y = df["mood"]

groups = pd.util.hash_pandas_object(
    X, index=False
).to_numpy()

print(f"Original records: {original_count}")
print(f"Duplicate records removed: {original_count - len(df)}")

print("\n===== MODEL PERFORMANCE BENCHMARK =====")
print(f"Total valid records: {len(df)}")
print(f"Unique feature vectors: {len(set(groups))}")

print("\nClass distribution:")
print(y.value_counts().to_string())

models = {
    "Majority Class Baseline": DummyClassifier(
        strategy="most_frequent"
    ),
    "Gaussian Naive Bayes": GaussianNB(),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced",
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced",
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    ),
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42,
)

splits = list(cv.split(X, y))

print("\nCross-validation fold sizes:")

for i, (train_idx, test_idx) in enumerate(splits, 1):
    print(
        f"Fold {i}: "
        f"train={len(train_idx)}, "
        f"test={len(test_idx)}"
    )

    assert not (
        set(groups[train_idx])
        & set(groups[test_idx])
    ), "Duplicate-input leakage detected"

    if set(y.iloc[train_idx]) != set(MOODS):
        raise ValueError(
            f"Fold {i} training set lacks a mood class."
        )

    if set(y.iloc[test_idx]) != set(MOODS):
        raise ValueError(
            f"Fold {i} test set lacks a mood class."
        )

results = []

for name, model in models.items():

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", model),
    ])

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=splits,
        scoring={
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
        },
        error_score="raise",
    )

    start = time.perf_counter()
    pipeline.fit(X, y)
    training_ms = (
        time.perf_counter() - start
    ) * 1000

    sample = X.iloc[[0]]

    # Warm-up prediction
    pipeline.predict(sample)

    start = time.perf_counter()

    for _ in range(100):
        pipeline.predict(sample)

    inference_ms = (
        time.perf_counter() - start
    ) * 1000 / 100

    results.append({
        "Model": name,
        "Accuracy (%)": round(
            np.mean(scores["test_accuracy"]) * 100, 2
        ),
        "Accuracy SD (%)": round(
            np.std(scores["test_accuracy"]) * 100, 2
        ),
        "Precision (%)": round(
            np.mean(scores["test_precision"]) * 100, 2
        ),
        "Recall (%)": round(
            np.mean(scores["test_recall"]) * 100, 2
        ),
        "F1 (%)": round(
            np.mean(scores["test_f1"]) * 100, 2
        ),
        "Training (ms)": round(training_ms, 3),
        "Inference (ms)": round(inference_ms, 3),
    })

results_df = pd.DataFrame(results)

print("\n===== BENCHMARK RESULTS =====")
print(results_df.to_string(index=False))

print("\nEvaluation methodology:")
print("3-fold stratified cross-validation")
print("Duplicate feature vectors removed before evaluation")
print("Macro-averaged precision, recall and F1-score")
print("Synthetic and simulated feedback only")
print("Timing measured on the local machine")
print("No application databases or models modified")

print("\n===== BENCHMARK COMPLETED =====")
