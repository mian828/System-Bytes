"""Train, tune, compare and evaluate regression models; save the best one.

Run:  python src/train.py
"""
import json
import warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from config import (MODEL_PATH, RESULTS_DIR, RANDOM_STATE, FEATURES, TARGET)
from data_utils import load_data, clean_data, build_preprocessor, split_xy
from eda import run_eda

warnings.filterwarnings("ignore")


def metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, y_pred)}


def get_models():
    """Model name -> (estimator, hyper-parameter grid). Tuning uses training data only."""
    return {
        "Linear Regression": (LinearRegression(), {}),
        "Decision Tree": (DecisionTreeRegressor(random_state=RANDOM_STATE),
                          {"model__max_depth": [3, 5, 7, None],
                           "model__min_samples_leaf": [1, 5, 10]}),
        "Random Forest": (RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
                          {"model__n_estimators": [200, 400],
                           "model__max_depth": [None, 8, 12],
                           "model__min_samples_leaf": [1, 3]}),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=RANDOM_STATE),
                              {"model__n_estimators": [100, 200],
                               "model__learning_rate": [0.05, 0.1],
                               "model__max_depth": [2, 3]}),
    }


def main():
    RESULTS_DIR.mkdir(exist_ok=True); MODEL_PATH.parent.mkdir(exist_ok=True)

    raw = load_data()
    print("########## 1. DATA EXPLORATION ##########")
    run_eda(raw)
    print("\n########## 2. DATA PREPROCESSING ##########")
    df = clean_data(raw)
    df.to_csv(RESULTS_DIR / "cleaned_housing.csv", index=False)
    X, y = split_xy(df)

    # Split BEFORE any fitting -> no leakage (encoders are fitted inside the pipeline on train only)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    print("\n########## 3. MODEL TRAINING ##########")
    rows, fitted = [], {}
    for name, (est, grid) in get_models().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])
        if grid:
            search = GridSearchCV(pipe, grid, cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
            search.fit(X_train, y_train)
            pipe, best = search.best_estimator_, search.best_params_
        else:
            pipe.fit(X_train, y_train); best = {}
        cv_rmse = -cross_val_score(pipe, X_train, y_train, cv=5,
                                   scoring="neg_root_mean_squared_error").mean()
        train_m = metrics(y_train, pipe.predict(X_train))
        test_m = metrics(y_test, pipe.predict(X_test))
        fitted[name] = pipe
        rows.append({"Model": name, "CV_RMSE(train)": cv_rmse,
                     "Train_R2": train_m["R2"], **{f"Test_{k}": v for k, v in test_m.items()},
                     "Best_Params": json.dumps({k.replace("model__", ""): v for k, v in best.items()})})
        print(f"{name:18s} CV-RMSE={cv_rmse:,.0f} | Test R2={test_m['R2']:.3f} | Test RMSE={test_m['RMSE']:,.0f}")

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print("\n########## 4. MODEL EVALUATION ##########")
    print(results.drop(columns="Best_Params").round(3).to_string(index=False))

    # Choose best model with cross-validation on TRAINING data (test set stays untouched)
    best_name = results.sort_values("CV_RMSE(train)").iloc[0]["Model"]
    best_model = fitted[best_name]
    print(f"\nBest model (lowest CV RMSE): {best_name}")

    joblib.dump({"model": best_model, "model_name": best_name, "features": FEATURES}, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")

    # ---- plots ----
    preds = best_model.predict(X_test)
    cmp = pd.DataFrame({"Actual": y_test.values, "Predicted": preds.round(0)})
    cmp["Error"] = cmp["Predicted"] - cmp["Actual"]
    cmp.to_csv(RESULTS_DIR / "actual_vs_predicted.csv", index=False)
    print("\nActual vs Predicted (first 10 test rows):"); print(cmp.head(10).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, preds, alpha=.6)
    lim = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax.plot(lim, lim, "r--"); ax.set_xlabel("Actual price"); ax.set_ylabel("Predicted price")
    ax.set_title(f"Actual vs Predicted - {best_name}")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "05_actual_vs_predicted.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    results.plot(x="Model", y="Test_RMSE", kind="bar", ax=ax[0], legend=False, color="#4c72b0")
    ax[0].set_title("Test RMSE (lower is better)"); ax[0].tick_params(axis="x", rotation=20)
    results.plot(x="Model", y="Test_R2", kind="bar", ax=ax[1], legend=False, color="#55a868")
    ax[1].set_title("Test R² (higher is better)"); ax[1].tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "06_model_comparison.png", dpi=130); plt.close(fig)

    # Feature importance (tree-based) or |coefficients| (linear)
    names = best_model.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    est = best_model.named_steps["model"]
    imp = est.feature_importances_ if hasattr(est, "feature_importances_") else np.abs(est.coef_)
    imp = pd.Series(imp, index=names).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6)); imp.plot(kind="barh", ax=ax, color="#8172b2")
    ax.set_title(f"Feature importance - {best_name}")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "07_feature_importance.png", dpi=130); plt.close(fig)

    # How does house area affect predicted price? (other features fixed at typical values)
    base = X_train.iloc[[0]].copy()
    for c in X_train.columns:
        base[c] = X_train[c].mode()[0] if X_train[c].dtype == object or str(X_train[c].dtype).startswith("str") \
            else int(round(X_train[c].median()))
    areas = np.arange(1500, 12001, 250)
    sweep = pd.concat([base.assign(area=a) for a in areas], ignore_index=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, m in fitted.items():
        ax.plot(areas, m.predict(sweep), label=name)
    ax.set_xlabel("Area (sq ft)"); ax.set_ylabel("Predicted price")
    ax.set_title("Effect of house area on predicted price"); ax.legend()
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "08_area_effect.png", dpi=130); plt.close(fig)

    # Plain-text report
    lines = ["MODEL EVALUATION REPORT", "=" * 60, f"Best model: {best_name}", ""]
    lines += [results.drop(columns="Best_Params").round(3).to_string(index=False), "",
              "Metric meaning:",
              " MAE  - average absolute error in price units (easy to interpret).",
              " MSE  - average squared error; penalises large mistakes heavily.",
              " RMSE - square root of MSE, in price units; typical size of an error.",
              " R2   - share of price variation explained by the model (1.0 = perfect).",
              "", "Large gap between Train_R2 and Test_R2 indicates overfitting."]
    (RESULTS_DIR / "evaluation_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
