"""Customer segmentation and churn analytics for European banking: Streamlit app.

Run locally:   streamlit run streamlit_app.py
The data comes from data/processed/bank_churn_prepared.csv (created by the notebook).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import utils

COLORS = {"blue": "#2E75B6", "teal": "#1B998B", "red": "#D62828", "orange": "#E07A1F",
          "grey": "#9AA9BC", "navy": "#0B2545"}
MIN_N = 100          # groups smaller than this are flagged

st.set_page_config(page_title="Bank churn analytics", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def get_data():
    return utils.load_data()


try:
    df_all = get_data()
except FileNotFoundError:
    st.error("Data file not found. Check that data/processed/bank_churn_prepared.csv is in the project folder.")
    st.stop()

BASELINE = utils.bank_churn_rate(df_all)          # bank-wide churn rate (%), fixed baseline


# ------------------------------------------------------------------ helpers
def fmt(value, decimals=0, suffix=""):
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:,.{decimals}f}{suffix}"


def style(fig, title, height=360):
    fig.update_layout(title=dict(text=title, x=0, xanchor="left", y=0.97), template="plotly_white", height=height,
                      margin=dict(l=50, r=20, t=70, b=20), legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    return fig


def churn_bar(data, col, title, height=340):
    """Churn rate for each group of one variable, with 95% confidence intervals."""
    t = utils.segment_table(data, col, BASELINE)
    fig = go.Figure(go.Bar(
        x=t["segment"], y=t["churn_rate"], marker_color=COLORS["blue"],
        error_y=dict(type="data", symmetric=False, array=(t["ci_high"] - t["churn_rate"]).tolist(),
                     arrayminus=(t["churn_rate"] - t["ci_low"]).tolist()),
        text=[f"{v:.1f}%" for v in t["churn_rate"]], textposition="inside", insidetextanchor="middle",
        customdata=t[["customers", "churned"]].to_numpy(),
        hovertemplate="%{x}<br>Churn rate: %{y:.1f}%<br>Customers: %{customdata[0]:,}<br>Churned: %{customdata[1]:,}<extra></extra>"))
    fig.add_hline(y=BASELINE, line_dash="dash", line_color=COLORS["red"])
    fig.update_yaxes(title_text="Churn rate (%)", rangemode="tozero")
    return style(fig, title, height), t


def heatmap_fig(data, row, col, title, height=380):
    rate, n = utils.two_way(data, row, col)
    text = []
    for r in rate.index:
        line = []
        for c in rate.columns:
            if pd.isna(rate.loc[r, c]):
                line.append("")
            else:
                star = "*" if n.loc[r, c] < MIN_N else ""
                line.append(f"{rate.loc[r, c]:.1f}%<br>n={int(n.loc[r, c])}{star}")
        text.append(line)
    fig = go.Figure(go.Heatmap(z=rate.to_numpy(), x=[str(c) for c in rate.columns], y=[str(r) for r in rate.index],
                               text=text, texttemplate="%{text}", colorscale="YlOrRd", zmin=0, zmax=70,
                               showscale=False, hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed")
    return style(fig, title, height)


_chart_counter = [0]


def show(fig):
    """Draw a chart. Every chart gets its own key, so two identical charts on one page never clash."""
    _chart_counter[0] += 1
    st.plotly_chart(fig, key=f"chart_{_chart_counter[0]}")


def show_table(t, name, rename=None, key=None):
    shown = t.rename(columns=rename or {})
    st.dataframe(shown.round(1), hide_index=True)
    st.download_button("Download table (CSV)", shown.round(2).to_csv(index=False).encode("utf-8"),
                       file_name=f"{name}.csv", mime="text/csv", key=key or name)


SEG_RENAME = {"segment": "Group", "customers": "Customers", "churned": "Churned", "churn_rate": "Churn rate (%)",
              "share_of_customers": "Share of customers (%)", "share_of_churners": "Share of churners (%)",
              "relative_risk": "Relative risk", "ci_low": "CI low (%)", "ci_high": "CI high (%)"}


# ------------------------------------------------------------------ sidebar: segment filters
st.sidebar.title("Segment filters")


def reset_filters():
    for label, (_, options) in utils.FILTERS.items():
        st.session_state[f"filter_{label}"] = list(options)


for label, (_, options) in utils.FILTERS.items():
    if f"filter_{label}" not in st.session_state:
        st.session_state[f"filter_{label}"] = list(options)

st.sidebar.button("Reset all filters", on_click=reset_filters)
selections = {label: st.sidebar.multiselect(label, options, key=f"filter_{label}")
              for label, (_, options) in utils.FILTERS.items()}

st.sidebar.subheader("High-value customers")
hv_label = st.sidebar.radio("Definition", list(utils.HIGH_VALUE_OPTIONS), index=0)
hv_col = utils.HIGH_VALUE_OPTIONS[hv_label]

df = utils.apply_filters(df_all, selections)
if df.empty:
    st.warning("No customers match these filters. Widen the selection or reset the filters.")
    st.stop()

# ------------------------------------------------------------------ header and KPI cards
st.title("Customer segmentation and churn analytics")
st.caption("European bank customers in France, Germany and Spain. The figures below update with the segment filters. "
           f"Bank-wide churn rate: {BASELINE:.2f}% ({len(df_all):,} customers).")
if len(df) < MIN_N:
    st.warning(f"Only {len(df)} customers match the filters, so rates are not reliable.")

k = utils.compute_kpis(df, BASELINE, hv_col)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Customers in selection", fmt(k["customers"]),
          delta=f"{k['customers'] / len(df_all) * 100:.1f}% of all customers", delta_color="off")
c2.metric("Overall churn rate", fmt(k["overall_churn_rate_%"], 2, "%"),
          delta=f"{k['overall_churn_rate_%'] - BASELINE:+.2f} pp vs bank", delta_color="inverse",
          help="Percentage of customers in the selection who exited")
c3.metric("High-value churn ratio", fmt(k["high_value_churn_rate_%"], 2, "%"),
          delta="n/a" if pd.isna(k["high_value_ratio_vs_overall"]) else f"{k['high_value_ratio_vs_overall']:.2f}x the bank rate",
          delta_color="off", help=f"Churn rate among high-value customers ({hv_label}); {k['high_value_customers']:,} in selection")
c4.metric("Engagement drop indicator", fmt(k["engagement_drop_pp"], 1, " pp"),
          help="Churn rate of inactive customers minus that of active customers (percentage points)")
c5.metric("Balance at risk", fmt(k["balance_at_risk"] / 1e6, 1, "M"),
          help="Total balance held by customers in the selection who exited")

g1, g2, g3, g4 = st.columns(4)
g1.metric("Geographic risk index: France", fmt(k["geo_risk_index_France"], 0), help="100 = bank-wide average. Above 100 is riskier.")
g2.metric("Geographic risk index: Germany", fmt(k["geo_risk_index_Germany"], 0))
g3.metric("Geographic risk index: Spain", fmt(k["geo_risk_index_Spain"], 0))
g4.caption("n/a means the filters leave no customers in the comparison group.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Overall churn summary", "Geography", "Age & tenure", "High-value explorer", "Drill-down", "Data notes"])

# ------------------------------------------------------------------ tab 1: overall churn summary
with tab1:
    left, right = st.columns(2)
    with left:
        donut = go.Figure(go.Pie(labels=["Retained", "Churned"], values=[k["customers"] - k["churned"], k["churned"]],
                                 hole=0.55, marker=dict(colors=[COLORS["grey"], COLORS["red"]]), sort=False))
        show(style(donut, "Churned vs retained customers", 340))
    with right:
        fig, _ = churn_bar(df, "engagement", "Churn rate by activity")
        show(fig)
    left, right = st.columns(2)
    with left:
        fig, _ = churn_bar(df, "Gender", "Churn rate by gender")
        show(fig)
    with right:
        fig, _ = churn_bar(df, "products_group", "Churn rate by number of products")
        show(fig)
    st.caption("Bars show the churn rate with its 95% confidence interval. The red dashed line is the bank-wide rate.")

    st.subheader("Churn rate for any segment")
    dim_label = st.selectbox("Segment variable", list(utils.DIMENSIONS), index=2)
    seg = utils.segment_table(df, utils.DIMENSIONS[dim_label], BASELINE)
    show_table(seg, f"churn_by_{utils.DIMENSIONS[dim_label]}", SEG_RENAME, key="seg_table")
    st.subheader("Churned vs retained customers (averages)")
    st.dataframe(utils.profile_table(df).rename_axis("Average").reset_index(), hide_index=True)

# ------------------------------------------------------------------ tab 2: geography
with tab2:
    left, right = st.columns(2)
    with left:
        fig, geo = churn_bar(df, "Geography", "Churn rate by country")
        show(fig)
    with right:
        idx = [k[f"geo_risk_index_{c}"] for c in utils.COUNTRIES]
        fig = go.Figure(go.Bar(x=utils.COUNTRIES, y=[0 if pd.isna(v) else v for v in idx], marker_color=COLORS["orange"],
                               text=[fmt(v, 0) for v in idx], textposition="auto"))
        fig.add_hline(y=100, line_dash="dash", line_color=COLORS["navy"])
        fig.update_yaxes(title_text="Index (100 = bank average)", rangemode="tozero")
        show(style(fig, "Geographic risk index", 340))
    other_label = st.selectbox("Break the countries down by",
                               ["Age group", "Gender", "Activity", "Balance segment", "Products", "Credit band"])
    show(heatmap_fig(df, "Geography", utils.DIMENSIONS[other_label], f"Churn rate: country by {other_label.lower()}"))
    st.caption("Each box shows the churn rate and the number of customers (n). A * marks a box with fewer than "
               f"{MIN_N} customers. Empty boxes have no customers.")
    country_tbl = geo.copy()
    country_tbl["risk_index"] = country_tbl["churn_rate"] / BASELINE * 100
    risk = utils.balance_at_risk_table(df, "Geography")[["group", "balance_at_risk"]].rename(columns={"group": "segment"})
    country_tbl = country_tbl.merge(risk, on="segment", how="left")
    country_tbl["balance_at_risk"] = country_tbl["balance_at_risk"] / 1e6
    show_table(country_tbl[["segment", "customers", "churned", "churn_rate", "risk_index", "share_of_churners", "balance_at_risk"]],
               "country_summary",
               {"segment": "Country", "customers": "Customers", "churned": "Churned", "churn_rate": "Churn rate (%)",
                "risk_index": "Risk index", "share_of_churners": "Share of churners (%)", "balance_at_risk": "Balance at risk (M)"},
               key="country_table")

# ------------------------------------------------------------------ tab 3: age and tenure
with tab3:
    left, right = st.columns(2)
    with left:
        fig, _ = churn_bar(df, "age_group", "Churn rate by age group")
        show(fig)
    with right:
        fig, _ = churn_bar(df, "tenure_group", "Churn rate by tenure group")
        show(fig)
    left, right = st.columns(2)
    with left:
        bands = utils.age_band_table(df)
        fig = go.Figure(go.Bar(x=bands["age_band"].astype(str), y=bands["churn_rate"], marker_color=COLORS["teal"],
                               customdata=bands[["customers"]].to_numpy(),
                               hovertemplate="%{x}<br>Churn rate: %{y:.1f}%<br>Customers: %{customdata[0]:,}<extra></extra>"))
        fig.add_hline(y=BASELINE, line_dash="dash", line_color=COLORS["red"])
        fig.update_yaxes(title_text="Churn rate (%)", rangemode="tozero")
        show(style(fig, "Churn rate by 5-year age band", 340))
    with right:
        years = utils.tenure_year_table(df)
        fig = go.Figure(go.Scatter(x=years["Tenure"], y=years["churn_rate"], mode="lines+markers", line=dict(color=COLORS["blue"]),
                                   customdata=years[["customers"]].to_numpy(),
                                   hovertemplate="%{x} years<br>Churn rate: %{y:.1f}%<br>Customers: %{customdata[0]:,}<extra></extra>"))
        fig.add_hline(y=BASELINE, line_dash="dash", line_color=COLORS["red"])
        fig.update_xaxes(title_text="Years with the bank", dtick=1)
        fig.update_yaxes(title_text="Churn rate (%)", rangemode="tozero")
        show(style(fig, "Churn rate by years with the bank", 340))
    left, right = st.columns(2)
    with left:
        show(heatmap_fig(df, "age_group", "tenure_group", "Churn rate: age group by tenure group"))
    with right:
        show(heatmap_fig(df, "age_group", "engagement", "Churn rate: age group by activity"))
    st.caption("The bank-wide churn rate is the red dashed line. * marks a box with fewer than "
               f"{MIN_N} customers.")

# ------------------------------------------------------------------ tab 4: high-value explorer
with tab4:
    hv_df = df[df[hv_col] == 1]
    st.markdown(f"**Definition:** {hv_label}. Change it in the sidebar.")
    if hv_df.empty:
        st.info("No high-value customers match the current filters.")
    else:
        hv_churned = int(hv_df["Exited"].sum())
        total_churned = max(int(df["Exited"].sum()), 1)
        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric("High-value customers", fmt(len(hv_df)))
        h2.metric("Churned", fmt(hv_churned))
        h3.metric("Churn rate", fmt(hv_df["Exited"].mean() * 100, 2, "%"),
                  delta=f"{hv_df['Exited'].mean() * 100 - BASELINE:+.2f} pp vs bank", delta_color="inverse")
        h4.metric("Share of all churners", fmt(hv_churned / total_churned * 100, 1, "%"))
        h5.metric("Balance at risk", fmt(hv_df.loc[hv_df["Exited"] == 1, "Balance"].sum() / 1e6, 1, "M"))

        a, b = st.columns(2)
        with a:
            fig, _ = churn_bar(hv_df, "Geography", "High-value churn rate by country")
            show(fig)
        with b:
            fig, _ = churn_bar(hv_df, "age_group", "High-value churn rate by age group")
            show(fig)
        a, b = st.columns(2)
        with a:
            fig, _ = churn_bar(hv_df, "engagement", "High-value churn rate by activity")
            show(fig)
        with b:
            fig, _ = churn_bar(hv_df, "products_group", "High-value churn rate by products")
            show(fig)

        st.subheader("Balance and salary")
        sample = df.sample(min(len(df), 2500), random_state=1)
        fig = go.Figure()
        for flag, name, colour in [(0, "Retained", COLORS["grey"]), (1, "Churned", COLORS["red"])]:
            part = sample[sample["Exited"] == flag]
            fig.add_trace(go.Scatter(x=part["EstimatedSalary"], y=part["Balance"], mode="markers", name=name,
                                     marker=dict(color=colour, size=5, opacity=0.55)))
        fig.update_xaxes(title_text="Estimated salary")
        fig.update_yaxes(title_text="Balance")
        show(style(fig, "Balance against salary (random sample of up to 2,500 customers)", 420))
        st.caption("Balance and salary are almost unrelated in this data, and churned customers are spread across the chart.")

        st.subheader("High-value customers who churned")
        churners = utils.high_value_churners(df, hv_col)
        st.caption(f"The {min(len(churners), 200)} with the largest balances (of {hv_churned:,}).")
        show_table(churners, "high_value_churners",
                   {"CustomerId": "Customer ID", "Geography": "Country", "EstimatedSalary": "Estimated salary",
                    "NumOfProducts": "Products", "engagement": "Activity"}, key="hv_table")

    st.subheader("Balance held by churned customers")
    risk_dim = st.selectbox("Split balance at risk by", ["Country", "Age group", "Activity", "Products"], key="risk_dim")
    risk = utils.balance_at_risk_table(df, utils.DIMENSIONS[risk_dim])
    fig = go.Figure(go.Bar(x=risk["group"], y=risk["balance_at_risk"] / 1e6, marker_color=COLORS["orange"],
                           text=[f"{v:.1f}%" for v in risk["share_of_balance_at_risk"]], textposition="auto"))
    fig.update_yaxes(title_text="Balance (millions)", rangemode="tozero")
    show(style(fig, f"Balance at risk by {risk_dim.lower()} (labels show the share)", 340))
    st.caption("Balance at risk is the balance held by customers who left. It is not revenue. "
               "The data has no revenue figures.")

# ------------------------------------------------------------------ tab 5: drill-down
with tab5:
    st.subheader("Compare two variables")
    d1, d2 = st.columns(2)
    row_label = d1.selectbox("Rows", list(utils.DIMENSIONS), index=0, key="row_dim")
    col_label = d2.selectbox("Columns", list(utils.DIMENSIONS), index=2, key="col_dim")
    if row_label == col_label:
        st.info("Pick two different variables.")
    else:
        show(heatmap_fig(df, utils.DIMENSIONS[row_label], utils.DIMENSIONS[col_label],
                                    f"Churn rate: {row_label.lower()} by {col_label.lower()}", 420))
        st.caption(f"A star (*) marks a box with fewer than {MIN_N} customers. Rates in small boxes are not reliable.")

    st.subheader("Drill into one group")
    e1, e2, e3 = st.columns(3)
    focus_label = e1.selectbox("Variable", list(utils.DIMENSIONS), index=0, key="focus_dim")
    focus_col = utils.DIMENSIONS[focus_label]
    options = [str(v) for v in df[focus_col].cat.categories if (df[focus_col].astype(str) == str(v)).any()]
    focus_value = e2.selectbox("Group", options, key="focus_value")
    split_label = e3.selectbox("Then split by", [l for l in utils.DIMENSIONS if l != focus_label], index=1, key="split_dim")
    group_df = df[df[focus_col].astype(str) == focus_value]
    gk = utils.compute_kpis(group_df, BASELINE, hv_col)
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Customers in group", fmt(gk["customers"]))
    f2.metric("Churn rate", fmt(gk["overall_churn_rate_%"], 2, "%"),
              delta=f"{gk['overall_churn_rate_%'] - BASELINE:+.2f} pp vs bank", delta_color="inverse")
    f3.metric("Relative risk", fmt(gk["overall_churn_rate_%"] / BASELINE, 2, "x"))
    f4.metric("Balance at risk", fmt(gk["balance_at_risk"] / 1e6, 1, "M"))
    if len(group_df) < MIN_N:
        st.warning(f"Only {len(group_df)} customers in this group, so rates are not reliable.")
    fig, split_tbl = churn_bar(group_df, utils.DIMENSIONS[split_label],
                               f"Churn rate within {focus_label.lower()} = {focus_value}, by {split_label.lower()}")
    show(fig)
    show_table(split_tbl, "drill_down", SEG_RENAME, key="drill_table")

# ------------------------------------------------------------------ tab 6: data notes
with tab6:
    st.markdown(f"""
**Data.** {len(df_all):,} bank customers in France, Germany and Spain. Each row is one customer, and `Exited` shows whether they
left the bank. It is a single snapshot with no dates, so it cannot show when customers left. The overall churn rate is {BASELINE:.2f}%.

**KPIs.**
- *Overall churn rate*: percentage of customers who exited.
- *Segment churn rate*: churn rate within a group, shown with a 95% confidence interval.
- *High-value churn ratio*: churn rate among high-value customers, and that rate divided by the bank-wide rate.
- *Geographic risk index*: a country's churn rate divided by the bank-wide rate, times 100 (100 = average). The baseline stays fixed, so the index is still meaningful when filters are applied.
- *Engagement drop indicator*: churn rate of inactive customers minus that of active customers, in percentage points.

These KPIs were checked against an independent SQL calculation in the analysis notebook (35 checks on the full data and 36 on filtered groups).

**Segments.** Age: under 30, 30-45, 46-60, over 60 (61 and older). Credit score: low (below 600), medium (600-699), high (700 and above).
Tenure: new (0-2 years), mid-term (3-6), long-term (7-10). Balance: zero-balance, low-balance (up to the median of non-zero balances, 119,840) and
high-balance (above it). These cutoffs are analyst choices, made without looking at churn rates.

**High-value customers.** By default, the high-balance segment. Two alternatives (top 25% and top 10% by balance) can be chosen in the sidebar to check whether conclusions depend on the definition.

**Limitations.**
- The patterns are associations in a snapshot, not proof of causes.
- Balance at risk is the balance held by customers who left. It is not revenue, because the data has no revenue figures.
- Groups with fewer than {MIN_N} customers (marked with *) give unreliable rates. Customers with 3 or more products are a small group (326).
- Gender and age describe patterns in the data. They should not be used to treat customers unequally.
""")
