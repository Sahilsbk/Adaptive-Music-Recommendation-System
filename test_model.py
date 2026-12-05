
import ast
import tempfile
from pathlib import Path
from types import SimpleNamespace

import joblib
import pandas as pd

from pymongo.errors import PyMongoError
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Extract the actual ML functions without launching Streamlit.
source_path = Path(__file__).with_name("music_recommender.py")
source_tree = ast.parse(source_path.read_text())

function_names = {
    "make_model",
    "train_model_from_feedback",
    "load_saved_model",
}

functions = [
    node for node in source_tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in function_names
]

assert len(functions) == len(function_names)

module = ast.Module(body=functions, type_ignores=[])

FEATURES = [
    "age",
    "heart_rate_before",
    "stress_dass_before",
    "stress_watch_before",
]

MOODS = ["relaxing", "cheerful", "soothing"]


class MockCollection:
    def __init__(self, records):
        self.records = records

    def find(self, *args, **kwargs):
        return [record.copy() for record in self.records]


# Synthetic fixtures used only for automated testing.
samples = [
    [21, 112, 32, 78, "relaxing"],
    [25, 118, 36, 85, "relaxing"],
    [30, 105, 30, 75, "relaxing"],
    [23, 115, 34, 82, "relaxing"],

    [20, 58, 8, 20, "cheerful"],
    [24, 55, 6, 15, "cheerful"],
    [28, 60, 10, 24, "cheerful"],
    [22, 57, 8, 18, "cheerful"],

    [21, 78, 16, 35, "soothing"],
    [26, 82, 18, 42, "soothing"],
    [29, 75, 14, 32, "soothing"],
    [23, 88, 20, 48, "soothing"],
]

records = [
    dict(zip(FEATURES + ["mood"], sample))
    for sample in samples
]


def run_tests():
    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = Path(temp_dir) / "test_model.joblib"

        namespace = {
            "pd": pd,
            "joblib": joblib,
            "FEATURES": FEATURES,
            "MOODS": MOODS,
            "MODEL_PATH": model_path,
            "PyMongoError": PyMongoError,
            "RandomForestClassifier": RandomForestClassifier,
            "SimpleImputer": SimpleImputer,
            "StandardScaler": StandardScaler,
            "Pipeline": Pipeline,
            "train_test_split": train_test_split,
            "accuracy_score": accuracy_score,
            "classification_report": classification_report,
            "st": SimpleNamespace(
                session_state=SimpleNamespace(
                    model=None,
                    metrics=""
                )
            ),
            "feedback_collection": None,
        }

        exec(
            compile(module, str(source_path), "exec"),
            namespace
        )

        train = namespace["train_model_from_feedback"]
        load = namespace["load_saved_model"]

        def set_records(data):
            namespace["feedback_collection"] = MockCollection(data)

        # TEST 1: Database unavailable.
        result = train()
        assert "MongoDB is unavailable" in result
        assert not model_path.exists()
        print("PASS: Database unavailable handling")

        # TEST 2: Insufficient feedback.
        set_records(records[:5])
        result = train()
        assert "At least 12" in result
        assert not model_path.exists()
        print("PASS: Minimum feedback requirement")

        # TEST 3: Missing required fields.
        set_records([{"mood": "soothing"} for _ in range(12)])
        result = train()
        assert "missing required training fields" in result
        print("PASS: Missing training fields rejected")

        # TEST 4: Unsupported mood labels.
        invalid_labels = [
            {**record, "mood": "unsupported"}
            for record in records
        ]

        set_records(invalid_labels)
        result = train()
        assert "0 valid feedback records" in result
        print("PASS: Unsupported mood labels rejected")

        # TEST 5: Invalid numerical ranges.
        invalid_features = [
            {
                **record,
                "age": -10,
                "heart_rate_before": 500,
                "stress_dass_before": 100,
                "stress_watch_before": float("inf"),
            }
            for record in records
        ]

        set_records(invalid_features)
        result = train()
        assert "0 valid feedback records" in result
        print("PASS: Invalid numerical records rejected")

        # TEST 6: Insufficient class diversity.
        single_class = [
            {**record, "mood": "soothing"}
            for record in records
        ]

        set_records(single_class)
        result = train()
        assert "at least two mood categories" in result
        print("PASS: Insufficient class diversity rejected")

        # TEST 7: Minimum count checked after cleaning.
        mixed_records = records[:10] + invalid_labels[:2]

        set_records(mixed_records)
        result = train()
        assert "10 valid feedback records" in result
        print("PASS: Minimum count rechecked after cleaning")

        # TEST 8: Successful model training and persistence.
        set_records(records)
        result = train()

        assert "Random Forest trained" in result, result
        assert model_path.exists()
        assert namespace["st"].session_state.model is not None
        assert "Holdout accuracy" in namespace["st"].session_state.metrics

        print("PASS: Random Forest training and persistence")

        # TEST 9: Reload the saved model.
        model = load()

        assert isinstance(model, Pipeline)
        assert isinstance(
            model.named_steps["classifier"],
            RandomForestClassifier
        )

        print("PASS: Saved model successfully reloaded")

        # TEST 10: Model inference.
        inputs = pd.DataFrame(
            [
                [21, 112, 32, 78],
                [26, 59, 8, 22],
                [21, 78, 16, 35],
            ],
            columns=FEATURES
        )

        predictions = model.predict(inputs)

        assert list(predictions) == [
            "relaxing",
            "cheerful",
            "soothing",
        ], predictions

        print("PASS: Model inference for all three mood categories")

        # TEST 11: Mood label normalization.
        normalized_records = [
            {
                **record,
                "mood": " " + record["mood"].upper() + " "
            }
            for record in records
        ]

        set_records(normalized_records)
        result = train()

        assert "Random Forest trained" in result, result
        print("PASS: Mood label normalization")

        # TEST 12: Partial missing and invalid feature handling.
        partial_records = [record.copy() for record in records]

        partial_records[0]["age"] = None
        partial_records[1]["heart_rate_before"] = 999
        partial_records[2]["stress_watch_before"] = "invalid"
        partial_records[3]["stress_dass_before"] = float("inf")

        set_records(partial_records)
        result = train()

        assert "Random Forest trained" in result, result
        print("PASS: Partial missing and invalid feature handling")

        print("\n===== ALL 12 MODEL TESTS PASSED =====")

    print("Temporary model artifacts removed.")
    print("Existing databases and models were not modified.")


if __name__ == "__main__":
    run_tests()
