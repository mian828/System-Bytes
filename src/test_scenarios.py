"""Testing requirements: small / medium / large houses, different bedrooms and
(extra) amenities, plus invalid / missing inputs.  Saves results + a screenshot image.

Run:  python src/test_scenarios.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import RESULTS_DIR, SCREENSHOT_DIR
from predict import predict_price

BASE = dict(area=5000, bedrooms=3, bathrooms=2, stories=2, parking=1, mainroad="yes",
            guestroom="no", basement="no", hotwaterheating="no", airconditioning="no",
            prefarea="no", furnishingstatus="semi-furnished")

VALID_CASES = {
    "Small house":            {**BASE, "area": 1800, "bedrooms": 2, "bathrooms": 1, "stories": 1, "parking": 0},
    "Medium house":           {**BASE},
    "Large house":            {**BASE, "area": 10000, "bedrooms": 5, "bathrooms": 4, "stories": 3, "parking": 3,
                               "airconditioning": "yes", "prefarea": "yes", "furnishingstatus": "furnished"},
    "Medium, 2 bedrooms":     {**BASE, "bedrooms": 2},
    "Medium, 4 bedrooms":     {**BASE, "bedrooms": 4},
    "Medium, 6 bedrooms":     {**BASE, "bedrooms": 6},
    "Medium + A/C + pref.area": {**BASE, "airconditioning": "yes", "prefarea": "yes"},
    "Medium, unfurnished":    {**BASE, "furnishingstatus": "unfurnished"},
}
INVALID_CASES = {
    "Negative area":          {**BASE, "area": -500},
    "Text in area":           {**BASE, "area": "big"},
    "Missing bedrooms":       {k: v for k, v in BASE.items() if k != "bedrooms"},
    "Empty bathrooms":        {**BASE, "bathrooms": ""},
    "Bedrooms = 50":          {**BASE, "bedrooms": 50},
    "Fractional floors":      {**BASE, "stories": 1.5},
    "Bad yes/no value":       {**BASE, "basement": "maybe"},
}

rows = []
for name, case in VALID_CASES.items():
    rows.append([name, f"{predict_price(case):,.0f}", "OK"])
for name, case in INVALID_CASES.items():
    try:
        predict_price(case); rows.append([name, "-", "NOT REJECTED (bug)"])
    except ValueError as e:
        rows.append([name, "-", f"Rejected: {e}"])

df = pd.DataFrame(rows, columns=["Test case", "Predicted price", "Result"])
print(df.to_string(index=False))
RESULTS_DIR.mkdir(exist_ok=True); SCREENSHOT_DIR.mkdir(exist_ok=True)
df.to_csv(RESULTS_DIR / "test_scenarios.csv", index=False)

fig, ax = plt.subplots(figsize=(13, 0.5 * len(df) + 1.2)); ax.axis("off")
tbl = ax.table(cellText=df.values, colLabels=df.columns, loc="center", cellLoc="left",
               colWidths=[.22, .15, .63])
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.5)
for (r, c), cell in tbl.get_celld().items():
    if r == 0: cell.set_facecolor("#4c72b0"); cell.set_text_props(color="white", weight="bold")
ax.set_title("Prediction test scenarios (estimates, not market prices)", pad=10)
fig.savefig(SCREENSHOT_DIR / "prediction_test_scenarios.png", dpi=140, bbox_inches="tight")
