"""Run the full ShelfLife pipeline on the real USAID data and write everything the app needs.

    python build.py

Outputs go to data/processed/ and models/. Takes about a minute on a laptop.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from shelflife.analysis import headline, replay
from shelflife.data import PROCESSED, ROOT, build_panel, distance_matrix
from shelflife.forecast import add_features, evaluate, predict, train
from shelflife.optimise import PlanSettings

BACKTEST_TRAIN_END = pd.Timestamp("2018-09-01")   # last forecast origin the backtest model sees (targets end Dec 2018)
REPLAY_ORIGINS = pd.date_range("2019-01-01", "2019-06-01", freq="MS")  # each has 3 real months after it
LIVE_TRAIN_END = pd.Timestamp("2019-06-01")
LIVE_ORIGIN = pd.Timestamp("2019-09-01")             # last month in the data -> plan for Oct–Dec 2019


def main():
    t0 = time.time()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)

    panel, sites, products = build_panel()
    dist = distance_matrix(sites)
    print(f"panel {panel.shape}, reported rows {int(panel['reported'].sum())}")

    # 1) headline insight
    h = headline(panel, dist)
    print(f"stock-outs: {h['stockout_events']}, with surplus <=100km same month: {h['fixable_events']} ({h['fixable_share']:.0%})")

    # 2) forecasting: train on data up to Sep 2018 origins, test on 2019 origins it never saw
    df = add_features(panel)
    model_bt = train(df, BACKTEST_TRAIN_END)
    model_bt.save_model(str(ROOT / "models" / "lgb_backtest.txt"))
    metrics, test_rows = evaluate(df, model_bt, "2019-01-01", "2019-06-01")
    print(metrics.to_string(index=False))

    # 3) forecasts for every 2019 month (snapshots the planner works from)
    snaps = df[(df["date"] >= "2019-01-01") & df["reported"]].copy()
    snaps["forecast3"] = predict(model_bt, snaps)
    snaps["forecast_model"] = "backtest (trained to Sep 2018)"
    model_live = train(df, LIVE_TRAIN_END)
    model_live.save_model(str(ROOT / "models" / "lgb_live.txt"))
    live_mask = snaps["date"] == LIVE_ORIGIN
    snaps.loc[live_mask, "forecast3"] = predict(model_live, snaps[live_mask])
    snaps.loc[live_mask, "forecast_model"] = "live (trained to Jun 2019)"

    # 4) replay 2019: plan each month with only what was known then, check against what happened next
    settings = PlanSettings()
    rep, rep_transfers = replay(panel, snaps, dist, REPLAY_ORIGINS, settings)
    print(rep.to_string(index=False))

    # feature importance for the deck
    imp = pd.DataFrame({"feature": model_bt.feature_name(), "gain": model_bt.feature_importance("gain")})
    imp = imp.sort_values("gain", ascending=False)
    imp["share"] = imp["gain"] / imp["gain"].sum()

    # 5) save
    keep = ["site_code", "product_code", "date", "region", "district", "site_type", "site_latitude", "site_longitude",
            "short_name", "product_type", "stock_end", "stock_distributed", "stock_received", "stock_adjustment", "average_monthly_consumption",
            "stock_stockout_days", "months_of_stock", "stockout", "reported"]
    hist = panel[keep].copy()
    for c in ["site_code", "product_code"]:
        hist[c] = hist[c].astype(str)
    hist.to_parquet(PROCESSED / "panel.parquet", index=False)

    snap_cols = keep + ["forecast3", "forecast_model"]
    snaps_out = snaps[snap_cols].copy()
    for c in ["site_code", "product_code", "region", "site_type"]:
        snaps_out[c] = snaps_out[c].astype(str)
    snaps_out.to_parquet(PROCESSED / "snapshots_2019.parquet", index=False)

    tr_out = test_rows[["site_code", "product_code", "date", "y3", "pred_model", "pred_amc", "pred_ma3", "pred_naive"]].copy()
    for c in ["site_code", "product_code"]:
        tr_out[c] = tr_out[c].astype(str)
    tr_out.to_parquet(PROCESSED / "forecast_test.parquet", index=False)

    sites.to_parquet(PROCESSED / "sites.parquet", index=False)
    products.to_parquet(PROCESSED / "products.parquet", index=False)
    h["_by_month"].to_csv(PROCESSED / "stockouts_by_month.csv", index=False)
    rep.to_csv(PROCESSED / "replay_2019.csv", index=False)
    if not rep_transfers.empty:
        rep_transfers.to_csv(PROCESSED / "replay_transfers_2019.csv", index=False)
    imp.to_csv(PROCESSED / "feature_importance.csv", index=False)

    tot = rep.sum(numeric_only=True)
    summary = {
        "headline": {k: v for k, v in h.items() if not k.startswith("_")},
        "forecast_eval": metrics.to_dict(orient="records"),
        "forecast_test_window": "forecast origins Jan–Jun 2019 (3-month totals, Feb–Sep 2019), model trained only on data up to Dec 2018",
        "replay": {
            "origins": f"{REPLAY_ORIGINS[0]:%b %Y} – {REPLAY_ORIGINS[-1]:%b %Y}",
            "settings": settings.__dict__,
            "transfers": int(tot["transfers"]),
            "units_moved": int(tot["units"]),
            "idle_units_moved": int(tot["idle_units_moved"]),
            "stockout_months_at_receivers": int(tot["stockout_months_at_receivers"]),
            "prevented_months": int(tot["prevented_months"]),
            "caused_months": int(tot["caused_months"]),
            "receivers_evaluated": int(tot["receivers_evaluated"]),
            "donors_evaluated": int(tot["donors_evaluated"]),
            "receiver_stockout_rate": float(rep["receiver_stockout_rate"].mean()),
            "base_stockout_rate": float(rep["base_stockout_rate"].mean()),
            "donor_safe_rate": float(rep["donor_safe_rate"].mean()),
            "median_km": float(rep_transfers["km"].median()) if not rep_transfers.empty else None,
        },
        "data": {
            "sites": int(sites.shape[0]),
            "products": int(products.shape[0]),
            "rows": int(panel["reported"].sum()),
            "source": "USAID Intelligent Forecasting Challenge – Côte d'Ivoire eLMIS extract, Jan 2016 – Sep 2019",
        },
    }
    (PROCESSED / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary["replay"], indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
