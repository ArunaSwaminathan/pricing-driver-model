# Pricing driver model

Explores **what moves an item's price** month to month: inventory coverage, demand level and volatility, seasonality, stock health and item class. It then asks the harder question, **is this good enough to recommend prices?** The honest answer here is *not on its own*. This README records why, what it's still useful for, and what would change the answer.

The whole project runs locally on synthetic data in a few seconds.

## The question

> Strategic Finance wants pricing recommendations grounded in data instead of intuition: which signals justify a price move, and what "fair price" would demand and stock levels suggest?

## Approach

| Step | What it does |
| --- | --- |
| **Features in SQL (DuckDB)** | Log demand and its 3-month average, demand versus trend, inventory coverage, 6-month volatility, a seasonal sine and cosine, stock health, item class, velocity group and warehouse. |
| **The right target** | The target is the price **relative to the item's own prior six months**, not the raw price. Raw price is mostly "is this an expensive item?", which inflates R² and hides the real drivers. The reference window never includes the current month. |
| **Two models, chosen on a holdout** | Ridge regression versus a gradient-boosted tree ensemble, trained on earlier months and tested on the last six. |
| **Benchmarks** | Both models are compared with a naive "price stays at its recent average" baseline. |
| **Metrics** | MAE, RMSE and MAPE in dollars, R² on the price index, and error by item class and velocity group. |
| **Drivers** | Permutation importance on the holdout. |
| **Business rules on any suggestion** | Never more than +8% or −10% from the current price, and never raise prices on items at risk of stocking out. |

## Results on the synthetic data

```
                        mae   rmse     r2   mape  r2_index
linear                2.559  3.927  0.993  0.036     0.213
tree_ensemble         2.439  3.702  0.994  0.034     0.288
naive_recent_average  3.243  4.918  0.989  0.045    -0.301
```

- The tree ensemble cuts the naive baseline's error by about a quarter, and it is **directionally right**. Inventory coverage, stock health and seasonality are the strongest signals.
- The R² of 0.99 on raw prices is misleading. On the price index, the models explain **under a third** of month-to-month movement.

## Why it isn't ready to set prices, and what would change that

1. **History shows prices the business already set, not why.** The model learns past pricing behavior, including its mistakes.
2. **Key drivers are missing.** Competitor prices, input costs, contracts, promotions and customer segment aren't in the data. The synthetic generator includes competitor prices and cost drift but deliberately leaves them out of the output, which is why the index R² stays low.
3. **Correlation isn't causation.** Tight stock and higher prices move together, but that doesn't mean raising prices on tight stock is right. Finance has to confirm how prices were actually set.

**What it's useful for now:** it shows the quantitative drivers of price, flags items whose price is far from what demand and stock would suggest, and supports what-if questions ("if coverage drops below 15 days, what usually happens to price?").

**What would make it a recommender:**
- Competitor price feeds and cost data.
- Finance's pricing rules, encoded explicitly.
- An elasticity model (price → volume), not just a price model.
- A controlled test on a small set of items before any wider rollout.

## Run it

```bash
pip install -e ".[dev]"
python scripts/generate_synthetic_pricing.py   # 300 items × warehouses × 36 months
pytest                                         # rules and no-leakage checks
python -m pricing.model                        # compare, explain, apply rules
```

Outputs go to `artifacts/pricing.duckdb`. The `price_predictions` table holds actual, predicted and rule-bounded suggested prices plus error for each item-month in the holdout. The `price_drivers` table holds the permutation importance.

## Questions to bring to Finance

- How are prices set or adjusted today: cost-plus, market-driven, or against competitor benchmarks?
- Which factors matter most: inventory, forecasts, competitors, costs or contracts?
- What rules apply, such as caps, floors, rounding or a maximum change per period?
- Does pricing differ by customer type, product class or market?
- How is pricing judged: margin, competitiveness, adoption or fill rate?

## Data

`scripts/generate_synthetic_pricing.py` creates fictional items, warehouses and monthly history. No real data is included.
