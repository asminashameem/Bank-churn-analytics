"""Data, KPI and table helpers for the churn analytics app.

Kept separate from streamlit_app.py so the calculations can be tested without a browser.
The data comes from data/processed/bank_churn_prepared.csv (created by the notebook).
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path(__file__).resolve().parent / "data" / "processed" / "bank_churn_prepared.csv"
COUNTRIES = ["France", "Germany", "Spain"]

ORDERS = {
    "age_group": ["Under 30", "30-45", "46-60", "Over 60"],
    "credit_band": ["Low", "Medium", "High"],
    "tenure_group": ["New", "Mid-term", "Long-term"],
    "balance_segment": ["Zero-balance", "Low-balance", "High-balance"],
    "salary_band": ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"],
    "engagement": ["Active", "Inactive"],
    "products_group": ["1", "2", "3+"],
    "card_status": ["Has card", "No card"],
    "Geography": COUNTRIES,
    "Gender": ["Female", "Male"],
}

# label shown to the user -> (column, options)
FILTERS = {
    "Country": ("Geography", ORDERS["Geography"]),
    "Gender": ("Gender", ORDERS["Gender"]),
    "Age group": ("age_group", ORDERS["age_group"]),
    "Credit band": ("credit_band", ORDERS["credit_band"]),
    "Tenure group": ("tenure_group", ORDERS["tenure_group"]),
    "Balance segment": ("balance_segment", ORDERS["balance_segment"]),
    "Salary band": ("salary_band", ORDERS["salary_band"]),
    "Activity": ("engagement", ORDERS["engagement"]),
    "Products": ("products_group", ORDERS["products_group"]),
}

# dimensions offered in the drill-down tab
DIMENSIONS = {**{label: col for label, (col, _) in FILTERS.items()}, "Credit card": "card_status"}

HIGH_VALUE_OPTIONS = {
    "High-balance (above the median of non-zero balances)": "high_value",
    "Top 25% by balance": "high_value_top25",
    "Top 10% by balance": "high_value_top10",
}


def load_data(path=None):
    df = pd.read_csv(path or DATA_FILE)
    for col, cats in ORDERS.items():
        df[col] = pd.Categorical(df[col].astype(str), categories=cats, ordered=col not in ("Geography", "Gender"))
    return df


def apply_filters(df, selections):
    """selections: {filter label: list of selected options}. Selecting every option means no filter."""
    mask = pd.Series(True, index=df.index)
    for label, selected in selections.items():
        col, options = FILTERS[label]
        if set(selected) != set(options):
            mask &= df[col].astype(str).isin(selected)
    return df[mask]


def wilson(k, n, z=1.96):
    """95% confidence interval for a rate k/n (Wilson method)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return centre - half, centre + half


def bank_churn_rate(df):
    """Bank-wide churn rate (%), the fixed baseline for the Geographic Risk Index."""
    return df["Exited"].mean() * 100


def compute_kpis(data, baseline, hv_col="high_value"):
    """KPIs for any group of customers (the whole file or a filtered part)."""
    if len(data) == 0:
        return None
    hv = data[data[hv_col] == 1]
    by_country = (data.groupby("Geography", observed=True)["Exited"].mean() * 100).reindex(COUNTRIES)
    by_engagement = data.groupby("engagement", observed=True)["Exited"].mean() * 100
    lost = data.loc[data["Exited"] == 1, "Balance"].sum()
    kpis = {
        "customers": len(data),
        "churned": int(data["Exited"].sum()),
        "overall_churn_rate_%": data["Exited"].mean() * 100,
        "high_value_customers": len(hv),
        "high_value_churn_rate_%": hv["Exited"].mean() * 100 if len(hv) else np.nan,
        "engagement_drop_pp": by_engagement.get("Inactive", np.nan) - by_engagement.get("Active", np.nan),
        "balance_at_risk": lost,
    }
    kpis["high_value_ratio_vs_overall"] = kpis["high_value_churn_rate_%"] / baseline
    for country in COUNTRIES:
        kpis[f"geo_risk_index_{country}"] = by_country[country] / baseline * 100
    return kpis


def segment_table(data, col, baseline):
    """Churn rate, confidence interval, share of churners and relative risk for each group of one variable."""
    g = data.groupby(col, observed=True)["Exited"].agg(customers="size", churned="sum").reset_index()
    g = g.rename(columns={col: "segment"})
    g["segment"] = g["segment"].astype(str)
    g["churn_rate"] = g["churned"] / g["customers"] * 100
    g["share_of_customers"] = g["customers"] / max(len(data), 1) * 100
    g["share_of_churners"] = g["churned"] / max(data["Exited"].sum(), 1) * 100
    g["relative_risk"] = g["churn_rate"] / baseline
    ci = [wilson(k, n) for k, n in zip(g["churned"], g["customers"])]
    g["ci_low"] = [c[0] * 100 for c in ci]
    g["ci_high"] = [c[1] * 100 for c in ci]
    return g


def two_way(data, row, col):
    rate = data.pivot_table(index=row, columns=col, values="Exited", aggfunc="mean", observed=True) * 100
    n = data.pivot_table(index=row, columns=col, values="Exited", aggfunc="size", observed=True)
    return rate, n


def age_band_table(data):
    bands = pd.cut(data["Age"], bins=[17, 24, 29, 34, 39, 44, 49, 54, 59, 64, 100],
                   labels=["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64", "65+"])
    t = data.groupby(bands, observed=True)["Exited"].agg(customers="size", churn_rate="mean").reset_index()
    t.columns = ["age_band", "customers", "churn_rate"]
    t["churn_rate"] *= 100
    return t


def tenure_year_table(data):
    t = data.groupby("Tenure")["Exited"].agg(customers="size", churn_rate="mean").reset_index()
    t["churn_rate"] *= 100
    return t


def profile_table(data):
    """Churned vs retained customers: averages of the main numeric columns."""
    cols = ["Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary", "CreditScore"]
    t = data.groupby("churn_label")[cols].mean().T
    return t.round(1)


def balance_at_risk_table(data, col, hv_col=None):
    churners = data[data["Exited"] == 1]
    t = churners.groupby(col, observed=True)["Balance"].agg(churners="size", balance_at_risk="sum").reset_index()
    t = t.rename(columns={col: "group"})
    t["group"] = t["group"].astype(str)
    total = max(churners["Balance"].sum(), 1)
    t["share_of_balance_at_risk"] = t["balance_at_risk"] / total * 100
    return t


def high_value_churners(data, hv_col, limit=200):
    cols = ["CustomerId", "Geography", "Gender", "Age", "Tenure", "Balance", "EstimatedSalary",
            "NumOfProducts", "engagement"]
    t = data[(data[hv_col] == 1) & (data["Exited"] == 1)][cols].sort_values("Balance", ascending=False)
    return t.head(limit)
