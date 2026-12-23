"""Data exploration: prints summary info and saves EDA plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_DIR, TARGET, NUMERIC_FEATURES, BINARY_FEATURES
from data_utils import load_data, clean_data


def run_eda(df: pd.DataFrame):
    RESULTS_DIR.mkdir(exist_ok=True)
    print("=== SAMPLE RECORDS ===");        print(df.head().to_string())
    print("\n=== DATA TYPES ===");           print(df.dtypes.to_string())
    print("\n=== MISSING VALUES ===");       print(df.isna().sum().to_string())
    print("\n=== DUPLICATES ===", df.duplicated().sum())
    print("\n=== PRICE STATISTICS ===")
    print(f"Average : {df[TARGET].mean():,.0f}")
    print(f"Minimum : {df[TARGET].min():,.0f}")
    print(f"Maximum : {df[TARGET].max():,.0f}")
    print(f"Median  : {df[TARGET].median():,.0f}")

    # Price distribution
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(df[TARGET], bins=30, color="#4c72b0", edgecolor="white")
    ax[0].set_title("Price distribution"); ax[0].set_xlabel("Price")
    ax[1].boxplot(df[TARGET], vert=False); ax[1].set_title("Price boxplot")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "01_price_distribution.png", dpi=130); plt.close(fig)

    # Correlation heatmap (numeric + yes/no encoded)
    enc = df.copy()
    for c in BINARY_FEATURES:
        enc[c] = (enc[c] == "yes").astype(int)
    corr = enc[[TARGET] + NUMERIC_FEATURES + BINARY_FEATURES].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im); ax.set_title("Correlation matrix")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "02_correlation_heatmap.png", dpi=130); plt.close(fig)
    print("\n=== CORRELATION WITH PRICE ===")
    print(corr[TARGET].drop(TARGET).sort_values(ascending=False).round(3).to_string())

    # Feature vs price
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].scatter(df["area"], df[TARGET], alpha=.5, s=12); axes[0, 0].set_title("Area vs Price")
    axes[0, 0].set_xlabel("Area (sq ft)")
    for ax, col in zip(axes.flat[1:], ["bedrooms", "bathrooms", "stories"]):
        df.groupby(col)[TARGET].mean().plot(kind="bar", ax=ax, color="#55a868")
        ax.set_title(f"Average price by {col}"); ax.set_ylabel("Avg price")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "03_features_vs_price.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.flat, BINARY_FEATURES):
        df.groupby(col)[TARGET].mean().plot(kind="bar", ax=ax, color="#c44e52")
        ax.set_title(f"Average price by {col}"); ax.tick_params(axis="x", rotation=0)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "04_amenities_vs_price.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    run_eda(clean_data(load_data()))
