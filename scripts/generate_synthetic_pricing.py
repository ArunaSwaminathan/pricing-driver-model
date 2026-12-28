"""Generate synthetic monthly price, demand and inventory history by item and warehouse.

Prices respond to inventory coverage (tight stock pushes price up), demand volatility,
seasonality and an item-class markup, plus noise. Some of the true drivers (competitor
prices, input costs) are deliberately left out of the output, the way real history often
lacks them, so the model's limits show up. No real data is used.

Usage: python scripts/generate_synthetic_pricing.py [--items 300] [--months 36] [--seed 9]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "item_months.csv"

ITEM_CLASSES = {"Generic": 1.0, "Brand": 1.6, "Specialty": 2.2, "Supply": 0.7}
WAREHOUSES = ["North", "South", "West"]


def generate(items: int, months: int, seed: int, end: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    periods = pd.period_range(end=pd.Period(end, "M"), periods=months, freq="M")
    rows = []
    for i in range(items):
        item = f"ITEM-{i:04d}"
        item_class = rng.choice(list(ITEM_CLASSES), p=[0.45, 0.25, 0.1, 0.2])
        base_price = rng.uniform(8, 90) * ITEM_CLASSES[item_class]
        base_demand = rng.gamma(3, 60)
        velocity = "Fast" if base_demand > 220 else "Medium" if base_demand > 120 else "Slow"
        for wh in rng.choice(WAREHOUSES, size=rng.integers(1, 4), replace=False):
            competitor = base_price * rng.uniform(0.9, 1.1)  # hidden driver
            cost_drift = 1.0  # hidden driver
            inventory = base_demand * rng.uniform(1.0, 2.5)
            demand_hist = []
            for p in periods:
                season = 1 + 0.15 * np.sin(2 * np.pi * (p.month - 3) / 12)
                demand = max(0.0, base_demand * season * rng.lognormal(0, 0.25))
                demand_hist.append(demand)
                recent = demand_hist[-6:]
                volatility = float(np.std(recent) / (np.mean(recent) + 1e-9)) if len(recent) > 2 else 0.2
                coverage_days = 30 * inventory / max(demand, 1.0)
                stock_health = "Stockout risk" if coverage_days < 10 else "Overstock" if coverage_days > 90 else "Healthy"
                cost_drift *= rng.normal(1.003, 0.01)
                competitor *= rng.normal(1.0, 0.02)
                price = (
                    0.55 * base_price * cost_drift
                    + 0.45 * competitor
                ) * (1 + 0.10 * (coverage_days < 15) - 0.06 * (coverage_days > 90) + 0.12 * min(volatility, 1)) * (
                    1 + 0.03 * np.sin(2 * np.pi * (p.month - 6) / 12)
                ) * rng.lognormal(0, 0.03)
                rows.append(
                    {
                        "month": p.to_timestamp(),
                        "item_id": item,
                        "warehouse": wh,
                        "item_class": item_class,
                        "velocity_group": velocity,
                        "demand_units": round(demand, 1),
                        "inventory_units": round(inventory, 1),
                        "inventory_coverage_days": round(coverage_days, 1),
                        "demand_volatility_6m": round(volatility, 3),
                        "stock_health": stock_health,
                        "unit_price": round(price, 2),
                    }
                )
                # replenish toward a target with some lag
                inventory = max(0.0, inventory - demand + base_demand * season * rng.uniform(0.7, 1.4))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=int, default=300)
    parser.add_argument("--months", type=int, default=36)
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--end", default="2026-11")
    args = parser.parse_args()
    df = generate(args.items, args.months, args.seed, args.end)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df):,} item-warehouse-months to {OUT}")


if __name__ == "__main__":
    main()
