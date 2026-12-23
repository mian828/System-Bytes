"""Prediction system: load the trained model, accept new house details, print an estimate.

Run:  python src/predict.py
"""
import joblib
import pandas as pd

from config import MODEL_PATH, FEATURES, VALID_RANGES, VALID_CHOICES

_ARTIFACT = None


def load_model():
    global _ARTIFACT
    if _ARTIFACT is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Trained model not found. Run `python src/train.py` first.")
        _ARTIFACT = joblib.load(MODEL_PATH)
    return _ARTIFACT


def validate_input(data: dict) -> pd.DataFrame:
    """Check missing / invalid values and return a one-row DataFrame. Raises ValueError."""
    missing = [f for f in FEATURES if f not in data or data[f] in (None, "")]
    if missing:
        raise ValueError(f"Missing value(s): {', '.join(missing)}")
    clean = {}
    for col, (lo, hi) in VALID_RANGES.items():
        try:
            val = float(data[col])
        except (TypeError, ValueError):
            raise ValueError(f"'{col}' must be a number (got {data[col]!r}).")
        if val != val or val in (float("inf"), float("-inf")):
            raise ValueError(f"'{col}' must be a finite number.")
        if not lo <= val <= hi:
            raise ValueError(f"'{col}' must be between {lo} and {hi} (got {val:g}).")
        if col != "area" and val != int(val):
            raise ValueError(f"'{col}' must be a whole number (got {val:g}).")
        clean[col] = int(val) if col != "area" else val
    for col, choices in VALID_CHOICES.items():
        val = str(data[col]).strip().lower()
        if val not in choices:
            raise ValueError(f"'{col}' must be one of {choices} (got {data[col]!r}).")
        clean[col] = val
    return pd.DataFrame([clean])[FEATURES]


def predict_price(data: dict) -> float:
    art = load_model()
    return float(art["model"].predict(validate_input(data))[0])


def _ask(prompt, cast=str, default=None):
    raw = input(f"{prompt}" + (f" [{default}]" if default is not None else "") + ": ").strip()
    return raw if raw else (default if default is not None else "")


def interactive():
    art = load_model()
    print("=" * 55)
    print(" HOUSE PRICE PREDICTOR  (model:", art["model_name"] + ")")
    print("=" * 55)
    while True:
        data = {
            "area": _ask("House area in sq ft (300-20000)"),
            "bedrooms": _ask("Number of bedrooms (1-10)"),
            "bathrooms": _ask("Number of bathrooms (1-10)"),
            "stories": _ask("Number of floors/stories (1-6)"),
            "parking": _ask("Parking spaces (0-6)", default="0"),
            "mainroad": _ask("On main road? (yes/no)", default="yes"),
            "guestroom": _ask("Guest room? (yes/no)", default="no"),
            "basement": _ask("Basement? (yes/no)", default="no"),
            "hotwaterheating": _ask("Hot water heating? (yes/no)", default="no"),
            "airconditioning": _ask("Air conditioning? (yes/no)", default="no"),
            "prefarea": _ask("In preferred area? (yes/no)", default="no"),
            "furnishingstatus": _ask("Furnishing (furnished/semi-furnished/unfurnished)",
                                     default="semi-furnished"),
        }
        try:
            price = predict_price(data)
            print(f"\n>>> Estimated price: {price:,.0f}")
            print("    (An estimate from past data - NOT a guaranteed market price.)\n")
        except ValueError as e:
            print(f"\n[Invalid input] {e}\n")
        if _ask("Predict another house? (y/n)", default="y").lower() != "y":
            break


if __name__ == "__main__":
    interactive()
