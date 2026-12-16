
import os
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "weather_models.pkl")


def save_models(history, scaler, isolation_forest, lof, trained_at):
    os.makedirs(MODEL_DIR, exist_ok=True)

    artifact = {
        "history": history,
        "scaler": scaler,
        "isolation_forest": isolation_forest,
        "lof": lof,
        "trained_at": trained_at,
        "version": 1,
    }

    temporary_path = MODEL_PATH + ".tmp"
    joblib.dump(artifact, temporary_path)
    os.replace(temporary_path, MODEL_PATH)


def load_models():
    if not os.path.exists(MODEL_PATH):
        return None

    artifact = joblib.load(MODEL_PATH)

    required = {
        "history",
        "scaler",
        "isolation_forest",
        "lof",
        "trained_at",
    }

    if not required.issubset(artifact):
        raise ValueError("Invalid model artifact. Retrain the models.")

    return artifact


def models_exist():
    return os.path.exists(MODEL_PATH)
