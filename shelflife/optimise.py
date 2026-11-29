"""Turn forecasts into a transfer plan: move surplus stock to the nearest clinics heading for a stock-out.

For each product we solve a small transport problem (linear program, HiGHS solver):
    minimise   sum(distance_km * units moved) + PENALTY * unmet need
    such that  each receiver gets at most what it needs,
               each donor gives at most its surplus,
               only pairs within `max_km` can trade.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

UNMET_PENALTY = 10_000.0  # km-equivalent cost of leaving one unit of need uncovered


@dataclass
class PlanSettings:
    max_km: float = 150.0          # longest trip we allow between two clinics
    donor_keep_months: float = 9.0  # a donor always keeps at least this many months of its own demand
    min_units: int = 1              # ignore transfers smaller than this


def site_status(snap: pd.DataFrame, s: PlanSettings) -> pd.DataFrame:
    """snap: one row per site x product at the planning month, with column `forecast3`."""
    out = snap.copy()
    out["rate_forecast"] = out["forecast3"] / 3.0
    # donors are judged on the larger of forecast and recorded consumption, so we never strip a busy clinic
    donor_rate = np.maximum(out["rate_forecast"], out["average_monthly_consumption"].fillna(0))
    out["need"] = np.floor(np.clip(out["forecast3"] - out["stock_end"], 0, None))
    out["surplus"] = np.floor(np.clip(out["stock_end"] - s.donor_keep_months * donor_rate, 0, None))
    # a clinic can't be both
    out.loc[out["need"] > 0, "surplus"] = 0
    rate = out["rate_forecast"].replace(0, np.nan)
    out["cover_months"] = out["stock_end"] / rate
    out["status"] = np.select(
        [out["need"] >= s.min_units, out["surplus"] >= s.min_units], ["short", "surplus"], default="ok"
    )
    return out


def plan_product(status: pd.DataFrame, dist: pd.DataFrame, s: PlanSettings) -> pd.DataFrame:
    recv = status[status["need"] >= s.min_units]
    don = status[status["surplus"] >= s.min_units]
    if recv.empty or don.empty:
        return pd.DataFrame()
    D = dist.loc[recv["site_code"], don["site_code"]].to_numpy()
    pairs = np.argwhere(D <= s.max_km)
    if len(pairs) == 0:
        return pd.DataFrame()
    nR, nP = len(recv), len(pairs)
    # variables: x_pair (nP) + unmet_r (nR)
    c = np.concatenate([D[pairs[:, 0], pairs[:, 1]] + 1.0, np.full(nR, UNMET_PENALTY)])
    A_eq = lil_matrix((nR, nP + nR))
    for k, (r, _) in enumerate(pairs):
        A_eq[r, k] = 1
    for r in range(nR):
        A_eq[r, nP + r] = 1
    b_eq = recv["need"].to_numpy(float)
    A_ub = lil_matrix((len(don), nP + nR))
    for k, (_, d) in enumerate(pairs):
        A_ub[d, k] = 1
    b_ub = don["surplus"].to_numpy(float)
    res = linprog(c, A_ub=A_ub.tocsr(), b_ub=b_ub, A_eq=A_eq.tocsr(), b_eq=b_eq, bounds=(0, None), method="highs")
    if res.status != 0:
        return pd.DataFrame()
    x = np.floor(res.x[:nP] + 1e-6)
    keep = x >= s.min_units
    if not keep.any():
        return pd.DataFrame()
    p = pairs[keep]
    r_rows, d_rows = recv.iloc[p[:, 0]], don.iloc[p[:, 1]]
    return pd.DataFrame({
        "product_code": r_rows["product_code"].to_numpy(),
        "from_site": d_rows["site_code"].to_numpy(),
        "to_site": r_rows["site_code"].to_numpy(),
        "units": x[keep].astype(int),
        "km": D[p[:, 0], p[:, 1]].round(1),
    })


def plan(snap: pd.DataFrame, dist: pd.DataFrame, s: PlanSettings | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (status per site x product, transfers) for one planning month."""
    s = s or PlanSettings()
    status = site_status(snap, s)
    plans = [plan_product(g, dist, s) for _, g in status.groupby("product_code", observed=True)]
    plans = [p for p in plans if not p.empty]
    transfers = pd.concat(plans, ignore_index=True) if plans else pd.DataFrame(
        columns=["product_code", "from_site", "to_site", "units", "km"])
    return status, transfers
