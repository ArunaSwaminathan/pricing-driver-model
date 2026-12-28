"""Checks on the business rules and on leakage in the price reference."""

import pandas as pd

from pricing import model


def test_rules_cap_moves_and_block_raises_on_stockout_risk():
    current = pd.Series([100.0, 100.0, 100.0, 100.0])
    suggested = pd.Series([130.0, 70.0, 104.0, 110.0])
    health = pd.Series(["Healthy", "Healthy", "Healthy", "Stockout risk"])
    out = model.apply_rules(current, suggested, health)
    assert out.tolist() == [108.0, 90.0, 104.0, 100.0]


def test_price_reference_excludes_current_month(tmp_path, monkeypatch):
    rows = []
    for i, price in enumerate([10.0, 10.0, 10.0, 50.0]):
        rows.append(
            {
                "month": f"2026-0{i + 1}-01",
                "item_id": "A",
                "warehouse": "North",
                "item_class": "Generic",
                "velocity_group": "Slow",
                "demand_units": 100,
                "inventory_units": 200,
                "inventory_coverage_days": 60,
                "demand_volatility_6m": 0.1,
                "stock_health": "Healthy",
                "unit_price": price,
            }
        )
    src = tmp_path / "item_months.csv"
    pd.DataFrame(rows).to_csv(src, index=False)
    monkeypatch.setattr(model, "SOURCE", src)
    df = model.load().sort_values("month")
    # The spike to 50 in the last month must not leak into that month's own reference
    last = df.iloc[-1]
    assert abs(last.log_price_ref - pd.Series([10.0]).apply(__import__("math").log).iloc[0]) < 1e-9
