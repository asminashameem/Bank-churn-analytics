"""Checks that the app's calculations match the independent results from the analysis notebook.

Run from the project folder:   python tests/test_kpis.py
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import utils  # noqa: E402

df = utils.load_data()
baseline = utils.bank_churn_rate(df)
expected = pd.read_csv(ROOT / "tests" / "kpi_test_cases.csv").set_index("scenario")

SCENARIOS = {
    "All customers": {},
    "Germany only": {"Country": ["Germany"]},
    "Women only": {"Gender": ["Female"]},
    "Age 46-60": {"Age group": ["46-60"]},
    "Inactive members": {"Activity": ["Inactive"]},
    "Germany, 46-60, inactive": {"Country": ["Germany"], "Age group": ["46-60"], "Activity": ["Inactive"]},
}
results = []

def check(name, actual, wanted, tol=1e-3):
    ok = bool(np.isclose(actual, wanted, atol=tol, equal_nan=True))
    results.append((name, ok))
    if not ok:
        print(f"FAIL  {name}: app = {actual}, expected = {wanted}")

# 1. KPIs for the six filter scenarios against the notebook's values
for scenario, selections in SCENARIOS.items():
    subset = utils.apply_filters(df, {**{label: list(opts) for label, (_, opts) in utils.FILTERS.items()}, **selections})
    k = utils.compute_kpis(subset, baseline)
    for key in expected.columns:
        check(f"{scenario}: {key}", k[key], expected.loc[scenario, key])

# 2. Basic facts about the data and the filters
check("customers", len(df), 10000)
check("churned", df["Exited"].sum(), 2037)
check("bank churn rate", baseline, 20.37, tol=0.005)
check("high-value (main)", df["high_value"].sum(), 3191)
check("high-value (top 25%)", df["high_value_top25"].sum(), 2500)
check("high-value (top 10%)", df["high_value_top10"].sum(), 1000)
all_options = {label: list(opts) for label, (_, opts) in utils.FILTERS.items()}
check("no filter keeps every row", len(utils.apply_filters(df, all_options)), 10000)
check("empty selection gives no rows", len(utils.apply_filters(df, {**all_options, "Country": []})), 0)
for col in ["Geography", "age_group", "balance_segment", "products_group"]:
    check(f"segments of {col} add up", utils.segment_table(df, col, baseline)["customers"].sum(), 10000)

# 3. An independent SQL check of the same calculations
sql_df = df.copy()
for col in sql_df.select_dtypes(include="category").columns:
    sql_df[col] = sql_df[col].astype(str)
con = sqlite3.connect(":memory:")
sql_df.to_sql("customers", con, index=False)

def sql_rate(where="1=1"):
    value = con.execute(f"SELECT 100.0 * SUM(Exited) / COUNT(*) FROM customers WHERE {where}").fetchone()[0]
    return np.nan if value is None else value

check("SQL: overall churn rate", baseline, sql_rate(), tol=1e-9)
check("SQL: Germany", utils.segment_table(df, "Geography", baseline).set_index("segment").loc["Germany", "churn_rate"],
      sql_rate("Geography = 'Germany'"), tol=1e-9)
check("SQL: high-value", utils.compute_kpis(df, baseline)["high_value_churn_rate_%"], sql_rate("high_value = 1"), tol=1e-9)

failed = [name for name, ok in results if not ok]
print(f"{len(results) - len(failed)} of {len(results)} checks passed")
sys.exit(1 if failed else 0)
