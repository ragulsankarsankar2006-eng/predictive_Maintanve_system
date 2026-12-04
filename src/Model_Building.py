from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"
MODEL_DIR = PROJECT_ROOT / "src" / "models"

FEATURE_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type_H",
    "Type_L",
    "Type_M",
]

RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def prepare_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    required = set(FEATURE_COLUMNS) - {
        "Type_H",
        "Type_L",
        "Type_M",
    }
    required.update({"Type", "Machine failure"})
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    features = df[
        [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            "Type",
        ]
    ].copy()

    encoded_type = pd.get_dummies(features["Type"], prefix="Type", dtype=int)
    features = pd.concat([features.drop(columns="Type"), encoded_type], axis=1)

    for column in ("Type_H", "Type_L", "Type_M"):
        if column not in features.columns:
            features[column] = 0

    features = features[FEATURE_COLUMNS]
    target = df["Machine failure"].astype(int)
    return features, target


def train() -> dict[str, float | str]:
    df = load_data()
    features, target = prepare_features(df)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(x_train_scaled, y_train)

    predictions = model.predict(x_test_scaled)
    probabilities = model.predict_proba(x_test_scaled)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "random_forest_model.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")

    print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Training rows: {len(x_train)}, testing rows: {len(x_test)}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 score:  {metrics['f1']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print(f"\nModel saved to: {MODEL_DIR / 'random_forest_model.pkl'}")
    print(f"Scaler saved to: {MODEL_DIR / 'scaler.pkl'}")
    return metrics


def predict_machine_failure(
    air_temp: float,
    process_temp: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
    machine_type: str,
) -> tuple[int, float]:
    machine_type = machine_type.upper()
    if machine_type not in {"H", "L", "M"}:
        raise ValueError("machine_type must be H, L, or M")

    model = joblib.load(MODEL_DIR / "random_forest_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")

    input_data = pd.DataFrame(
        [
            {
                "Air temperature [K]": air_temp,
                "Process temperature [K]": process_temp,
                "Rotational speed [rpm]": rotational_speed,
                "Torque [Nm]": torque,
                "Tool wear [min]": tool_wear,
                "Type_H": int(machine_type == "H"),
                "Type_L": int(machine_type == "L"),
                "Type_M": int(machine_type == "M"),
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    scaled_input = scaler.transform(input_data)
    prediction = int(model.predict(scaled_input)[0])
    failure_index = list(model.classes_).index(1)
    probability = float(model.predict_proba(scaled_input)[0][failure_index])
    return prediction, probability


if __name__ == "__main__":
    train()
