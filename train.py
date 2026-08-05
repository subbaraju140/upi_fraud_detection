import joblib
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/upi_fraud.csv")
MODEL_PATH = Path("models/model.pkl")
SCALER_PATH = Path("models/scaler.pkl")


def create_sample_dataset(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return

    data = pd.DataFrame(
        {
            "amount": [100, 250, 1200, 80, 3000, 56, 450, 1500, 90, 2000],
            "merchant": [0, 1, 2, 0, 2, 1, 0, 2, 1, 2],
            "device": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "location": [0, 1, 2, 1, 2, 0, 1, 2, 0, 1],
            "time": [9, 14, 3, 22, 1, 18, 8, 2, 20, 5],
            "is_fraud": [0, 0, 1, 0, 1, 0, 0, 1, 0, 1],
        }
    )
    data.to_csv(path, index=False)


def train_model() -> None:
    create_sample_dataset(DATA_PATH)
    df = pd.read_csv(DATA_PATH)

    X = df[["amount", "merchant", "device", "location", "time"]]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    print("Accuracy:", round(accuracy_score(y_test, preds), 4))
    print(classification_report(y_test, preds))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(StandardScaler(), SCALER_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
