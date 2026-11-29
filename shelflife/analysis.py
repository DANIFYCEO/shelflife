"""Headline insight + 2019 replay (backtest) of the transfer planner against what really happened."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .optimise import PlanSettings, plan

SURPLUS_MONTHS = 6.0   # "surplus" = more than 6 months of stock on the shelf
EXPIRY_MONTHS = 12.0   # "expiry risk" = more than a year of stock on the shelf
NEARBY_KM = 100.0


def headline(panel: pd.DataFrame, dist: pd.DataFrame) -> dict:
    """How often did a clinic run out while a clinic nearby sat on surplus of the same product, same month?"""
    rep = panel[panel["reported"]].copy()
    amc = rep["average_monthly_consumption"]
    rep["surplus_units"] = np.where(amc > 0, rep["stock_end"] - SURPLUS_MONTHS * amc, rep["stock_end"])
    rep["is_surplus"] = rep["surplus_units"] > 0
    events = rep[rep["stockout"]]
    matched, matched_units_needed = 0, 0.0
    match_flags = []
    surplus = rep[rep["is_surplus"]]
    surplus_groups = {k: g for k, g in surplus.groupby(["date", "product_code"], observed=True)}
    for ev in events.itertuples(index=False):
        g = surplus_groups.get((ev.date, ev.product_code))
        ok = False
        if g is not None:
            need = max(ev.average_monthly_consumption, 1)
            d = dist.loc[ev.site_code, g["site_code"]].to_numpy()
            ok = bool(((d <= NEARBY_KM) & (g["surplus_units"].to_numpy() >= need) & (g["site_code"].to_numpy() != ev.site_code)).any())
        match_flags.append(ok)
        if ok:
            matched += 1
            matched_units_needed += max(ev.average_monthly_consumption, 1)
    events = events.assign(fixable=match_flags)
    by_year = events.groupby(events["date"].dt.year).agg(stockouts=("fixable", "size"), fixable=("fixable", "sum")).reset_index()
    by_month = events.groupby("date").agg(stockouts=("fixable", "size"), fixable=("fixable", "sum")).reset_index()

    last = rep[rep["date"] == rep["date"].max()]
    lamc = last["average_monthly_consumption"]
    over12 = last[(lamc > 0) & (last["stock_end"] > EXPIRY_MONTHS * lamc)]
    zero_use = last[(lamc == 0) & (last["stock_end"] > 0)]
    return {
        "stockout_events": int(len(events)),
        "fixable_events": int(matched),
        "fixable_share": float(matched / max(len(events), 1)),
        "months_covered": f"{rep['date'].min():%b %Y} – {rep['date'].max():%b %Y}",
        "latest_month": f"{rep['date'].max():%b %Y}",
        "expiry_risk_lines": int(len(over12)),
        "expiry_risk_units_excess": int((over12["stock_end"] - EXPIRY_MONTHS * over12["average_monthly_consumption"]).sum()),
        "dead_stock_lines": int(len(zero_use)),
        "dead_stock_units": int(zero_use["stock_end"].sum()),
        "by_year": by_year.to_dict(orient="records"),
        "_by_month": by_month,
        "_events": events,
    }


def _window(panel: pd.DataFrame, origin: pd.Timestamp) -> dict:
    """Real records for the 3 months after `origin`, keyed by (site, product); only pairs that reported all 3."""
    w = panel[(panel["date"] > origin) & (panel["date"] <= origin + pd.DateOffset(months=3))]
    w = w.sort_values("date")
    out = {}
    for key, g in w.groupby(["site_code", "product_code"], observed=True):
        if g["reported"].sum() == 3:
            out[key] = g
    return out


def evaluate_plan(panel: pd.DataFrame, origin: pd.Timestamp, status: pd.DataFrame, transfers: pd.DataFrame) -> dict:
    """Replay the next 3 months of REAL records (actual receipts, adjustments and consumption) with the
    planned transfers added, and count stock-out months prevented at receivers and caused at donors.

    The one estimated quantity: in a month a clinic was stocked out, true demand is unknown (you can't
    dispense what you don't have), so we use the larger of its recorded AMC and our forecast rate.
    """
    win = _window(panel, origin)
    st = status.set_index(["site_code", "product_code"])
    base = [k for k in win if st.index.isin([k]).any() and (st.loc[k, "average_monthly_consumption"] or 0) > 0]
    base_rate = float(np.mean([win[k]["stockout"].any() for k in base])) if base else np.nan

    empty = dict(origin=origin, transfers=0, units=0, receivers=0, receivers_evaluated=0, receiver_stockout_rate=np.nan,
                 base_stockout_rate=base_rate, stockout_months_at_receivers=0, prevented_months=0, caused_months=0,
                 donors_evaluated=0, donor_safe_rate=np.nan, idle_units_moved=0, median_km=np.nan)
    if transfers.empty:
        return empty

    recv = transfers.groupby(["to_site", "product_code"])["units"].sum()
    don = transfers.groupby(["from_site", "product_code"])["units"].sum()

    prevented = so_recv = n_recv_eval = n_recv_so = 0
    for key, units_in in recv.items():
        g = win.get(key)
        if g is None or key not in st.index:
            continue
        n_recv_eval += 1
        row = st.loc[key]
        rate_ref = max(float(row["average_monthly_consumption"] or 0), float(row["forecast3"]) / 3.0, 1.0)
        s = float(row["stock_end"]) + units_in
        any_so = False
        for r in g.itertuples(index=False):
            demand = r.stock_distributed if not r.stockout else max(r.stock_distributed, rate_ref)
            s = s + r.stock_received + r.stock_adjustment - demand
            if r.stockout:
                so_recv += 1
                any_so = True
                if s > 0:
                    prevented += 1
            s = max(s, 0.0)
        n_recv_so += any_so

    caused = n_don_eval = n_don_safe = 0
    idle = 0.0
    for key, units_out in don.items():
        g = win.get(key)
        if g is None:
            continue
        n_don_eval += 1
        ends = g["stock_end"].to_numpy(float)
        after = ends - units_out                      # same real receipts & dispensing, minus what we sent away
        newly_out = (after <= 0) & (ends > 0)
        caused += int(newly_out.sum())
        n_don_safe += int(not newly_out.any())
        idle += min(units_out, ends.min())            # units the donor never needed in those 3 months

    return dict(
        origin=origin,
        transfers=int(len(transfers)),
        units=int(transfers["units"].sum()),
        receivers=int(len(recv)),
        receivers_evaluated=n_recv_eval,
        receiver_stockout_rate=n_recv_so / n_recv_eval if n_recv_eval else np.nan,
        base_stockout_rate=base_rate,
        stockout_months_at_receivers=so_recv,
        prevented_months=prevented,
        caused_months=caused,
        donors_evaluated=n_don_eval,
        donor_safe_rate=n_don_safe / n_don_eval if n_don_eval else np.nan,
        idle_units_moved=int(idle),
        median_km=float(transfers["km"].median()),
    )


def replay(panel: pd.DataFrame, snaps: pd.DataFrame, dist: pd.DataFrame, origins, s: PlanSettings | None = None):
    rows, all_transfers = [], []
    for o in origins:
        snap = snaps[snaps["date"] == o]
        status, tr = plan(snap, dist, s)
        rows.append(evaluate_plan(panel, o, status, tr))
        if not tr.empty:
            all_transfers.append(tr.assign(origin=o))
    res = pd.DataFrame(rows)
    trs = pd.concat(all_transfers, ignore_index=True) if all_transfers else pd.DataFrame()
    return res, trs
