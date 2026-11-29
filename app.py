"""ShelfLife – move medicine before it expires.   streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from shelflife.analysis import evaluate_plan
from shelflife.data import SHORT_NAMES, distance_matrix
from shelflife.messages import ai_available, ai_rewrite, instruction
from shelflife.optimise import PlanSettings, plan

P = Path(__file__).parent / "data" / "processed"
st.set_page_config(page_title="ShelfLife – move medicine before it expires", page_icon="💊", layout="wide")

RED, AMBER, GREEN, INK = [220, 53, 69], [245, 159, 0], [46, 160, 67], "#1f2933"


@st.cache_data
def load():
    summary = json.loads((P / "summary.json").read_text())
    panel = pd.read_parquet(P / "panel.parquet")
    snaps = pd.read_parquet(P / "snapshots_2019.parquet")
    sites = pd.read_parquet(P / "sites.parquet")
    fc = pd.read_parquet(P / "forecast_test.parquet")
    so_month = pd.read_csv(P / "stockouts_by_month.csv", parse_dates=["date"])
    replay = pd.read_csv(P / "replay_2019.csv", parse_dates=["origin"])
    imp = pd.read_csv(P / "feature_importance.csv")
    return summary, panel, snaps, sites, fc, so_month, replay, imp


summary, panel, snaps, sites, fc, so_month, replay, imp = load()
dist = distance_matrix(sites)
sites_i = sites.set_index("site_code")
H, R = summary["headline"], summary["replay"]

# ---------------- sidebar ----------------
st.sidebar.title("ShelfLife")
st.sidebar.caption("Plan settings")
months = sorted(snaps["date"].unique())
labels = {m: pd.Timestamp(m).strftime("%b %Y") + (" · live plan" if m == months[-1] else "") for m in months}
origin = st.sidebar.selectbox("Planning month", months, index=len(months) - 1, format_func=lambda m: labels[m])
origin = pd.Timestamp(origin)
product_opts = ["All products"] + sorted(SHORT_NAMES.values())
product = st.sidebar.selectbox("Product", product_opts)
max_km = st.sidebar.slider("Longest trip between clinics (km)", 25, 300, 150, 25)
keep = st.sidebar.slider("Donor clinics always keep (months of their own use)", 3, 12, 9)
lang = st.sidebar.radio("Instruction language", ["English", "Français"], horizontal=True)
lang = "fr" if lang == "Français" else "en"
st.sidebar.divider()
st.sidebar.caption(
    f"Data: {summary['data']['source']}. {summary['data']['sites']} clinics, {summary['data']['products']} products, "
    f"{summary['data']['rows']:,} monthly stock reports."
)

# ---------------- header ----------------
st.title("ShelfLife: move medicine before it expires")
st.markdown(
    f"In Côte d'Ivoire's public health network, **{H['fixable_share']:.0%} of stock-outs** "
    f"({H['fixable_events']:,} of {H['stockout_events']:,}, {H['months_covered']}) happened while a clinic "
    f"**within 100 km had surplus of the same product that same month**. ShelfLife forecasts each clinic's demand, "
    "then plans the shortest transfers that move idle stock to clinics about to run out."
)

snap = snaps[snaps["date"] == origin].copy()
settings = PlanSettings(max_km=float(max_km), donor_keep_months=float(keep))
status, transfers = plan(snap, dist, settings)
status["product"] = status["product_code"].map(SHORT_NAMES)
if not transfers.empty:
    transfers["product"] = transfers["product_code"].map(SHORT_NAMES)
    st_i = status.set_index(["site_code", "product_code"])
    rk = list(zip(transfers["to_site"], transfers["product_code"]))
    dk = list(zip(transfers["from_site"], transfers["product_code"]))
    transfers["receiver_weeks_left"] = [st_i.loc[k, "cover_months"] * 4.345 for k in rk]
    out_tot = transfers.groupby(["from_site", "product_code"])["units"].transform("sum")
    donor_rate = [max(st_i.loc[k, "rate_forecast"], st_i.loc[k, "average_monthly_consumption"] or 0) for k in dk]
    donor_stock = [st_i.loc[k, "stock_end"] for k in dk]
    transfers["donor_months_after"] = [(s - o) / r if r > 0 else np.nan for s, o, r in zip(donor_stock, out_tot, donor_rate)]

view_status = status if product == "All products" else status[status["product"] == product]
view_tr = transfers if (transfers.empty or product == "All products") else transfers[transfers["product"] == product]

tab_plan, tab_problem, tab_fc, tab_impact, tab_how = st.tabs(
    ["Transfer plan", "The problem", "Forecast accuracy", "Impact (2019 replay)", "How it works"])

# ---------------- transfer plan ----------------
with tab_plan:
    live = origin == pd.Timestamp(months[-1])
    st.caption(
        f"Plan made with data up to the end of **{origin:%B %Y}**, covering the next 3 months. "
        + ("This is the live plan (latest month in the data)." if live else
           "This is a replay: the model never saw anything after this month, so we can check the plan against what really happened.")
    )
    c = st.columns(5)
    c[0].metric("Clinic-product lines heading for a stock-out", int((view_status["status"] == "short").sum()))
    c[1].metric("Lines holding surplus", int((view_status["status"] == "surplus").sum()))
    c[2].metric("Transfers planned", 0 if view_tr.empty else len(view_tr))
    c[3].metric("Units moved", 0 if view_tr.empty else f"{int(view_tr['units'].sum()):,}")
    c[4].metric("Median trip", "–" if view_tr.empty else f"{view_tr['km'].median():.0f} km")

    agg = view_status.groupby("site_code").agg(short=("status", lambda s: (s == "short").sum()),
                                               surplus=("status", lambda s: (s == "surplus").sum())).reset_index()
    agg = agg.merge(sites, on="site_code")
    senders = set() if view_tr.empty else set(view_tr["from_site"])
    receivers = set() if view_tr.empty else set(view_tr["to_site"])
    BOTH, GREY = [80, 70, 160], [150, 160, 160]

    def colour(code, short, surplus):
        if code in senders and code in receivers:
            return BOTH
        if code in receivers:
            return RED
        if code in senders:
            return AMBER
        return RED if short > 0 else (GREY if surplus > 0 else GREEN)

    agg["color"] = [colour(c, a, b) for c, a, b in zip(agg["site_code"], agg["short"], agg["surplus"])]
    agg["label"] = agg["site_type"] + " " + agg["site_code"] + " · " + agg["site_district"].str.title()
    agg["radius"] = 2500 + 900 * (agg["short"] + agg["surplus"])
    outline = json.loads((Path(__file__).parent / "data" / "raw" / "civ_outline.geojson").read_text())
    layers = [pdk.Layer("GeoJsonLayer", outline, stroked=True, filled=True, get_fill_color=[233, 229, 218, 120],
                        get_line_color=[138, 154, 157], line_width_min_pixels=1),
              pdk.Layer("ScatterplotLayer", agg, get_position=["site_longitude", "site_latitude"], get_fill_color="color",
                        get_radius="radius", pickable=True, opacity=0.85, stroked=True, get_line_color=[255, 255, 255])]
    if not view_tr.empty:
        arcs = view_tr.merge(sites.add_prefix("f_"), left_on="from_site", right_on="f_site_code").merge(
            sites.add_prefix("t_"), left_on="to_site", right_on="t_site_code")
        arcs["w"] = np.clip(np.log1p(arcs["units"]) / 1.5, 1, 4)
        arcs["label"] = arcs["units"].astype(str) + " × " + arcs["product"] + ": " + arcs["from_site"] + " → " + arcs["to_site"] + " (" + arcs["km"].round(0).astype(int).astype(str) + " km)"
        layers.append(pdk.Layer("ArcLayer", arcs, get_source_position=["f_site_longitude", "f_site_latitude"],
                                get_target_position=["t_site_longitude", "t_site_latitude"], get_source_color=AMBER,
                                get_target_color=RED, get_width="w", pickable=True))
    st.pydeck_chart(pdk.Deck(layers=layers, map_style=pdk.map_styles.CARTO_LIGHT,
                             initial_view_state=pdk.ViewState(latitude=7.4, longitude=-5.5, zoom=5.6, pitch=30),
                             tooltip={"text": "{label}"}), height=520)
    st.caption("🔴 receives stock (or short with no donor in range) · 🟠 sends surplus · 🟣 sends one product, receives another · "
               "⚪ surplus no one nearby needs · 🟢 fine · arcs run from donor (orange end) to receiver (red end)")

    if view_tr.empty:
        st.info("No transfers needed with these settings.")
    else:
        view_tr = view_tr.sort_values(["receiver_weeks_left", "km"])
        view_tr["instruction"] = [instruction(r, sites_i, lang) for _, r in view_tr.iterrows()]
        st.subheader("Transfer instructions")
        st.dataframe(view_tr[["instruction", "units", "product", "from_site", "to_site", "km"]].rename(columns={
            "instruction": "What to do", "units": "Units", "product": "Product", "from_site": "From", "to_site": "To", "km": "km"}),
            width="stretch", hide_index=True, height=320)
        st.download_button("Download transfer plan (CSV)", view_tr.drop(columns=["product_code"]).to_csv(index=False),
                           file_name=f"shelflife_plan_{origin:%Y_%m}.csv")
        if ai_available():
            if st.button("Write the top 10 as a WhatsApp message with AI"):
                with st.spinner("Writing…"):
                    try:
                        st.success(ai_rewrite(view_tr["instruction"].head(10).tolist(), lang))
                    except Exception as e:  # never let the demo break on an API hiccup
                        st.warning(f"AI writer unavailable right now ({e.__class__.__name__}). The instructions above are ready to send.")

    if not live and origin <= pd.Timestamp("2019-06-01"):
        ev = evaluate_plan(panel, origin, status, transfers)
        st.subheader("What actually happened in the next 3 months")
        e = st.columns(4)
        e[0].metric("Stock-out months this plan would have prevented", ev["prevented_months"])
        e[1].metric("Stock-out months it risked at donor clinics", ev["caused_months"])
        e[2].metric("Donor clinics never affected", f"{ev['donor_safe_rate']:.0%}" if pd.notna(ev["donor_safe_rate"]) else "–")
        e[3].metric("Units moved that donors never needed", f"{ev['idle_units_moved']:,}")
        st.caption("Replayed on the real 2019 records: actual deliveries, adjustments and consumption, plus the planned transfers. "
                   "All products, regardless of the product filter.")

# ---------------- problem ----------------
with tab_problem:
    a = st.columns(3)
    a[0].metric("Stock-outs recorded", f"{H['stockout_events']:,}", help="Clinic-product-months where a product the clinic normally dispenses hit zero (or stock-out days were logged)")
    a[1].metric("…with surplus ≤100 km away, same month", f"{H['fixable_share']:.0%}")
    a[2].metric(f"Lines with >12 months of stock ({H['latest_month']})", f"{H['expiry_risk_lines']:,}",
                help="Clinic-product lines holding more than a year of stock: the stock most likely to expire on the shelf")
    fig = go.Figure()
    fig.add_bar(x=so_month["date"], y=so_month["fixable"], name="Surplus was available nearby", marker_color="#f59f00")
    fig.add_bar(x=so_month["date"], y=so_month["stockouts"] - so_month["fixable"], name="No surplus nearby", marker_color="#adb5bd")
    fig.update_layout(barmode="stack", title="Stock-outs per month", height=380, legend=dict(orientation="h", y=-0.2),
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")
    by_year = pd.DataFrame(H["by_year"]).rename(columns={"date": "Year", "stockouts": "Stock-outs", "fixable": "Surplus nearby"})
    by_year["Share"] = (by_year["Surplus nearby"] / by_year["Stock-outs"]).map("{:.0%}".format)
    st.dataframe(by_year, hide_index=True)
    st.markdown(
        f"In {H['latest_month']} alone, **{H['dead_stock_lines']:,} clinic-product lines** held stock "
        f"({H['dead_stock_units']:,} units) with **zero recorded consumption**. That stock isn't helping anyone where it is."
    )

# ---------------- forecast ----------------
with tab_fc:
    m = pd.DataFrame(summary["forecast_eval"])
    st.markdown(f"Tested on **{summary['forecast_test_window']}**. Error = WAPE (total absolute error ÷ total actual), lower is better.")
    fig = px.bar(m.sort_values("wape"), x="wape", y="method", orientation="h", text=m.sort_values("wape")["wape"].map("{:.1%}".format),
                 color="method", color_discrete_sequence=["#2ea043", "#868e96", "#adb5bd", "#ced4da"])
    fig.update_layout(showlegend=False, height=300, xaxis_title="Forecast error (WAPE)", yaxis_title="", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    best, amc = m.iloc[0], m[m["method"].str.startswith("eLMIS")].iloc[0]
    st.success(f"ShelfLife's forecast error is **{1 - best['wape'] / amc['wape']:.0%} lower** than the average-monthly-consumption "
               "rule the eLMIS uses today, and that's on months the model never saw.")
    c1, c2 = st.columns([2, 1])
    with c1:
        pairs = fc.groupby(["site_code", "product_code"])["y3"].sum().sort_values(ascending=False).head(60).reset_index()
        pairs["name"] = pairs["site_code"] + " · " + pairs["product_code"].map(SHORT_NAMES)
        pick = st.selectbox("Clinic · product", pairs["name"])
        sc, pc = pairs[pairs["name"] == pick][["site_code", "product_code"]].iloc[0]
        one = fc[(fc["site_code"] == sc) & (fc["product_code"] == pc)].sort_values("date")
        fig = go.Figure()
        fig.add_scatter(x=one["date"], y=one["y3"], name="Actual (next 3 months)", line=dict(color=INK, width=3))
        fig.add_scatter(x=one["date"], y=one["pred_model"], name="ShelfLife", line=dict(color="#2ea043"))
        fig.add_scatter(x=one["date"], y=one["pred_amc"], name="eLMIS AMC × 3", line=dict(color="#adb5bd", dash="dot"))
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Forecast made at end of", legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")
    with c2:
        nice = {"roll12": "12-month avg use", "roll6": "6-month avg use", "roll3": "3-month avg use", "average_monthly_consumption": "eLMIS avg use",
                "site_code": "Which clinic", "stock_end": "Stock on hand", "pair_mean": "Long-run avg use", "max6": "6-month peak use",
                "lag0": "Use this month", "lag1": "Use last month", "prod_region_mean": "Regional demand", "recv_roll6": "Recent deliveries",
                "months_of_stock": "Months of stock", "product_code": "Product", "amc_lag3": "eLMIS avg 3 months ago", "month": "Calendar month",
                "stock_ordered": "Quantity ordered", "zero_share6": "Share of zero months", "region": "Region", "site_type": "Clinic type"}
        top = imp.head(10).iloc[::-1].assign(feature=lambda d: d["feature"].map(nice).fillna(d["feature"]))
        fig = px.bar(top, x="share", y="feature", orientation="h")
        fig.update_layout(height=360, title="What the model leans on", xaxis_tickformat=".0%", margin=dict(l=10, r=10, t=40, b=10), yaxis_title="")
        st.plotly_chart(fig, width="stretch")

# ---------------- impact ----------------
with tab_impact:
    st.markdown(
        f"We replayed **{R['origins']}** month by month. Each month ShelfLife planned transfers using only what was known then "
        f"(clinics keep ≥{R['settings']['donor_keep_months']:.0f} months, trips ≤{R['settings']['max_km']:.0f} km). We then replayed the "
        "next 3 months of **real** records (deliveries, adjustments, consumption) with those transfers added."
    )
    k = st.columns(4)
    k[0].metric("Stock-out months prevented", R["prevented_months"])
    k[1].metric("Stock-out months risked at donors", R["caused_months"])
    k[2].metric("Units moved", f"{R['units_moved']:,}", help="Dispensing units")
    k[3].metric("…of which donors never needed", f"{R['idle_units_moved'] / R['units_moved']:.0%}")
    k2 = st.columns(4)
    k2[0].metric("Donor clinics never affected", f"{R['donor_safe_rate']:.0%}")
    k2[1].metric("Median trip", f"{R['median_km']:.0f} km")
    k2[2].metric("Receivers that really did stock out", f"{R['receiver_stockout_rate']:.0%}", help="vs the network-wide base rate on the right")
    k2[3].metric("Network-wide 3-month stock-out rate", f"{R['base_stockout_rate']:.0%}")
    rp = replay.copy()
    rp["Month"] = rp["origin"].dt.strftime("%b %Y")
    st.dataframe(rp[["Month", "transfers", "units", "prevented_months", "caused_months", "donor_safe_rate", "idle_units_moved", "median_km"]].rename(columns={
        "transfers": "Transfers", "units": "Units", "prevented_months": "Stock-out months prevented", "caused_months": "Risked at donors",
        "donor_safe_rate": "Donors unaffected", "idle_units_moved": "Idle units moved", "median_km": "Median km"}).style.format(
        {"Donors unaffected": "{:.0%}", "Median km": "{:.0f}"}), hide_index=True, width="stretch")
    st.caption("One estimate is needed: in a month a clinic was out of stock its true demand is unknown, so we use the larger of its "
               "recorded average monthly consumption and our forecast. 'Risked at donors' assumes donors get no extra resupply, so it's a worst case.")

# ---------------- how ----------------
with tab_how:
    st.markdown("""
**1. Forecast.** For every clinic and product, a LightGBM model (Poisson loss, built for lumpy, often-zero demand) predicts
how much will be dispensed over the next 3 months. It uses recent consumption, stock on hand, deliveries, seasonality and
regional demand, and is blended with the eLMIS's own average monthly consumption.

**2. Flag.** A clinic is *short* if its stock won't cover the forecast. It has *surplus* if it holds more than N months of
its own use (default 9, judged on the higher of forecast and recorded consumption, so busy clinics are never stripped).

**3. Optimise.** For each product, a linear program (SciPy/HiGHS) matches surplus to need, minimising kilometres
travelled and only allowing trips under the distance limit. Unmet need carries a heavy penalty, so coverage comes first.

**4. Act.** Every transfer becomes a one-line instruction in French or English that a district pharmacist can forward on WhatsApp.
With an API key, an LLM can bundle them into one message.

**Data.** USAID Intelligent Forecasting Challenge: Côte d'Ivoire eLMIS extract, Jan 2016 – Sep 2019. 156 public clinics,
11 contraceptive products, real GPS coordinates. No synthetic data.

**Limits.** The dataset has no expiry dates, so "expiry risk" uses months of stock on hand as a proxy. Transport cost is
straight-line distance. Both are easy to swap for real batch expiry dates and road distances in a live eLMIS.
""")
