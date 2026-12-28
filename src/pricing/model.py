"""Explore what drives price variation, and decide whether the model is fit to recommend prices.

Builds features in DuckDB, compares a linear model with a gradient-boosted tree ensemble on
a time-based holdout, reports MAE, RMSE and R² overall and by segment, ranks drivers by
permutation importance, and applies business rules to any "fair price" it suggests.

Usage: python -m pricing.model [--holdout-months 6]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parents[2]
SOURCE = PROJECT_DIR / "data" / "item_months.csv"
ARTIFACTS = PROJECT_DIR / "artifacts"

FEATURE_SQL = """
SELECT
    *,
    LN(unit_price) AS log_price,
    LN(1 + inventory_coverage_days) AS log_coverage,
    LN(1 + demand_units) AS log_demand,
    AVG(LN(1 + demand_units)) OVER w3 AS log_demand_3m,
    LN(1 + demand_units) - AVG(LN(1 + demand_units)) OVER w3 AS demand_vs_3m,
    SIN(2 * PI() * MONTH(month) / 12) AS month_sin,
    COS(2 * PI() * MONTH(month) / 12) AS month_cos,
    -- the item's own price level over the prior six months (never the current month)
    AVG(LN(unit_price)) OVER w6 AS log_price_ref
FROM read_csv_auto('{source}')
WINDOW w3 AS (PARTITION BY item_id, warehouse ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW),
       w6 AS (PARTITION BY item_id, warehouse ORDER BY month ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING)
"""

NUMERIC = ["log_coverage", "log_demand", "log_demand_3m", "demand_vs_3m", "demand_volatility_6m", "month_sin", "month_cos"]
CATEGORICAL = ["item_class", "velocity_group", "warehouse", "stock_health"]
# Target: this month's price relative to the item's recent level. That asks the real question
# (what moves price up or down?) instead of "is this a cheap or an expensive item?"
TARGET = "log_price_index"

# Business rules applied to any suggested price
MAX_INCREASE = 0.08  # never suggest more than +8% over the current price
MAX_DECREASE = 0.10
NO_INCREASE_ON = {"Stockout risk"}  # don't raise prices on items customers can't get


def load() -> pd.DataFrame:
    df = duckdb.sql(FEATURE_SQL.format(source=SOURCE.as_posix())).df()
    df = df.dropna(subset=["log_price_ref"])
    df[TARGET] = df.log_price - df.log_price_ref
    return df


def linear_model() -> Pipeline:
    pre = ColumnTransformer(
        [("num", StandardScaler(), NUMERIC), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)]
    )
    return Pipeline([("pre", pre), ("model", RidgeCV(alphas=np.logspace(-3, 2, 12)))])


def tree_model() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
        ]
    )
    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, categorical_features=list(range(len(NUMERIC), len(NUMERIC) + len(CATEGORICAL))), random_state=42
    )
    return Pipeline([("pre", pre), ("model", model)])


def scores(y_true_price: np.ndarray, y_pred_price: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true_price, y_pred_price)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_price, y_pred_price))),
        "r2": float(r2_score(y_true_price, y_pred_price)),
        "mape": float(np.mean(np.abs(y_pred_price / y_true_price - 1))),
    }


def apply_rules(current: pd.Series, suggested: pd.Series, stock_health: pd.Series) -> pd.Series:
    lo, hi = current * (1 - MAX_DECREASE), current * (1 + MAX_INCREASE)
    out = suggested.clip(lower=lo, upper=hi)
    no_raise = stock_health.isin(NO_INCREASE_ON)
    out[no_raise] = np.minimum(out[no_raise], current[no_raise])
    return out.round(2)


def run(holdout_months: int = 6) -> dict:
    df = load()
    cutoff = df.month.max() - pd.DateOffset(months=holdout_months - 1)
    train, test = df[df.month < cutoff], df[df.month >= cutoff]
    X_cols = NUMERIC + CATEGORICAL

    results, fitted = {}, {}
    for name, make in (("linear", linear_model), ("tree_ensemble", tree_model)):
        m = make().fit(train[X_cols], train[TARGET])
        pred = np.exp(test.log_price_ref.to_numpy() + m.predict(test[X_cols]))
        results[name] = scores(test.unit_price.to_numpy(), pred)
        # R² on the price index is the honest one: R² on raw prices is inflated by item price levels
        results[name]["r2_index"] = float(r2_score(test[TARGET], m.predict(test[X_cols])))
        fitted[name] = (m, pred)
    # Naive benchmark: next month's price equals the recent average
    results["naive_recent_average"] = scores(test.unit_price.to_numpy(), np.exp(test.log_price_ref.to_numpy()))
    results["naive_recent_average"]["r2_index"] = float(r2_score(test[TARGET], np.zeros(len(test))))
    best = min((k for k in results if k != "naive_recent_average"), key=lambda k: results[k]["rmse"])
    model, pred = fitted[best]

    # Driver ranking on the holdout
    imp = permutation_importance(model, test[X_cols], test[TARGET], n_repeats=5, random_state=42, scoring="neg_mean_absolute_error")
    drivers = pd.DataFrame({"feature": X_cols, "importance": imp.importances_mean}).sort_values("importance", ascending=False)

    test = test.assign(predicted_price=pred.round(2), abs_pct_error=np.abs(pred / test.unit_price - 1))
    by_segment = (
        test.groupby(["item_class", "velocity_group"]).abs_pct_error.agg(["mean", "count"]).rename(columns={"mean": "mape"}).round(3)
    )
    test["suggested_price"] = apply_rules(test.unit_price, test.predicted_price, test.stock_health)

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect((ARTIFACTS / "pricing.duckdb").as_posix())
    con.register("_t", test[["month", "item_id", "warehouse", "item_class", "velocity_group", "stock_health", "unit_price", "predicted_price", "suggested_price", "abs_pct_error"]])
    con.execute("CREATE OR REPLACE TABLE price_predictions AS SELECT * FROM _t")
    con.register("_d", drivers)
    con.execute("CREATE OR REPLACE TABLE price_drivers AS SELECT * FROM _d")
    con.close()

    print(f"Train {len(train):,} rows, holdout {len(test):,} rows (last {holdout_months} months)")
    print(pd.DataFrame(results).T.round(3).to_string())
    print(f"Chosen on holdout RMSE: {best}")
    print("\nTop drivers (permutation importance, holdout):")
    print(drivers.head(6).round(4).to_string(index=False))
    print("\nError by segment:")
    print(by_segment.to_string())
    moved = (np.abs(test.suggested_price / test.unit_price - 1) > 0.02).mean()
    print(f"\nRule-bounded suggestions move price by more than 2% on {moved:.0%} of item-months")
    return {"results": results, "best": best, "drivers": drivers}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-months", type=int, default=6)
    run(parser.parse_args().holdout_months)


if __name__ == "__main__":
    main()
