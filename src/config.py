"""Shared paths and column definitions for the House Price Prediction project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Housing.csv"
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"
RESULTS_DIR = ROOT / "results"
SCREENSHOT_DIR = ROOT / "screenshots"

TARGET = "price"
NUMERIC_FEATURES = ["area", "bedrooms", "bathrooms", "stories", "parking"]
BINARY_FEATURES = ["mainroad", "guestroom", "basement", "hotwaterheating",
                   "airconditioning", "prefarea"]
MULTI_FEATURES = ["furnishingstatus"]
CATEGORICAL_FEATURES = BINARY_FEATURES + MULTI_FEATURES
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Allowed ranges / values used to validate user input and detect invalid records
VALID_RANGES = {
    "area": (300, 20000),       # square feet
    "bedrooms": (1, 10),
    "bathrooms": (1, 10),
    "stories": (1, 6),          # number of floors
    "parking": (0, 6),
}
VALID_CHOICES = {
    **{c: ["yes", "no"] for c in BINARY_FEATURES},
    "furnishingstatus": ["furnished", "semi-furnished", "unfurnished"],
}
RANDOM_STATE = 42
