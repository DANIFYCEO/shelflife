"""Generates and executes notebooks/ShelfLife_analysis.ipynb (python notebooks/make_notebook.py from the repo root)."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# ShelfLife: analysis notebook\n\n**10Alytics Global Hackathon 2026 · SDG 12 · Health track**\n\n"
       "Question: can we cut both medicine waste *and* stock-outs by moving idle stock between nearby clinics, "
       "guided by a demand forecast?\n\n"
       "Data: USAID Intelligent Forecasting Challenge, Côte d'Ivoire eLMIS extract (Jan 2016 – Sep 2019): "
       "156 public clinics, 11 contraceptive products, monthly stock reports, clinic GPS coordinates. All real, nothing synthetic."),
    code("import sys, json\nsys.path.insert(0, '..')\nimport numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
         "from shelflife.data import build_panel, distance_matrix, SHORT_NAMES\n"
         "from shelflife.analysis import headline, replay\n"
         "from shelflife.forecast import add_features, train, evaluate, predict\n"
         "from shelflife.optimise import PlanSettings, plan\n"
         "pd.set_option('display.width', 160); plt.rcParams['figure.figsize'] = (11, 4)"),
    md("## 1. Data preparation\nOne row per clinic × product × month. Months a clinic didn't report stay as gaps (not zeros) so time features line up. "
       "The stock balance `initial + received − distributed + adjustment = end` holds on every row."),
    code("panel, sites, products = build_panel()\nraw = panel[panel.reported]\n"
         "print(f'{len(raw):,} reports · {raw.site_code.nunique()} clinics · {raw.product_code.nunique()} products · {raw.date.min():%b %Y} – {raw.date.max():%b %Y}')\n"
         "chk = raw.stock_initial + raw.stock_received - raw.stock_distributed + raw.stock_adjustment - raw.stock_end\n"
         "print('rows breaking the stock balance:', int((chk != 0).sum()))\nproducts[['product_code','product_type','short_name']]"),
    code("monthly = raw.groupby('date').stock_distributed.sum()\nax = monthly.plot(title='Total units dispensed per month (all clinics)', color='#2ea043')\nax.set_xlabel(''); plt.show()"),
    md("## 2. The problem in one number\nA **stock-out** = a clinic that normally dispenses a product (average monthly consumption > 0) ends the month with none, or logs stock-out days. "
       "**Surplus** = more than 6 months of stock on the shelf. For every stock-out we ask: did a clinic within 100 km have enough surplus of the same product that same month?"),
    code("dist = distance_matrix(sites)\nh = headline(panel, dist)\n"
         "print(f\"{h['stockout_events']:,} stock-outs; {h['fixable_events']:,} ({h['fixable_share']:.0%}) had surplus of the same product within 100 km, same month\")\n"
         "pd.DataFrame(h['by_year'])"),
    code("bm = h['_by_month']\nfig, ax = plt.subplots()\n"
         "ax.bar(bm.date, bm.fixable, width=25, color='#f59f00', label='Surplus available within 100 km')\n"
         "ax.bar(bm.date, bm.stockouts - bm.fixable, bottom=bm.fixable, width=25, color='#adb5bd', label='No surplus nearby')\n"
         "ax.set_title('Stock-outs per month'); ax.legend(); plt.show()"),
    code("print(f\"In {h['latest_month']}: {h['expiry_risk_lines']} clinic-product lines hold >12 months of stock; \"\n"
         "      f\"{h['dead_stock_lines']} lines hold {h['dead_stock_units']:,} units with zero recorded use.\")"),
    md("## 3. Forecasting 3-month demand\nTarget: units dispensed over the next 3 months. Model: LightGBM with Poisson loss (lumpy, often-zero demand), blended 50/50 with the "
       "eLMIS's own average monthly consumption (AMC). **Train** on forecast origins up to Sep 2018 (targets end Dec 2018); **test** on Jan–Jun 2019 origins the model never saw."),
    code("df = add_features(panel)\nmodel = train(df, pd.Timestamp('2018-09-01'))\nmetrics, test = evaluate(df, model, '2019-01-01', '2019-06-01')\nmetrics.round(3)"),
    code("amc = metrics.set_index('method').loc['eLMIS average monthly consumption', 'wape']\nbest = metrics.iloc[0].wape\n"
         "print(f'Error reduction vs the eLMIS AMC rule: {1 - best/amc:.0%}')\n"
         "imp = pd.Series(model.feature_importance('gain'), index=model.feature_name()).sort_values()\n(imp/imp.sum()).tail(10).plot.barh(title='Feature importance (gain share)', color='#2ea043'); plt.show()"),
    md("## 4. From forecast to a transfer plan\nFor each product, a linear program (SciPy HiGHS) moves surplus to clinics whose stock won't cover the forecast, minimising kilometres. "
       "Donors always keep ≥9 months of their own use (judged on the higher of forecast and AMC); trips ≤150 km."),
    code("snaps = df[(df.date >= '2019-01-01') & df.reported].copy()\nsnaps['forecast3'] = predict(model, snaps)\n"
         "status, tr = plan(snaps[snaps.date == '2019-03-01'], dist, PlanSettings())\ntr['product'] = tr.product_code.map(SHORT_NAMES)\n"
         "print(status.status.value_counts().to_dict(), '|', len(tr), 'transfers,', tr.units.sum(), 'units, median', tr.km.median(), 'km')\n"
         "tr.sort_values('units', ascending=False).head(10)"),
    md("## 5. Impact: replaying 2019 on real records\nEach month Jan–Jun 2019 we plan with only what was known then, then replay the next 3 months of **actual** deliveries, adjustments and consumption "
       "with the transfers added. We count stock-out months **prevented** at receivers and **caused** at donors. One estimate is needed: true demand in a stocked-out month "
       "is unknown, so we use max(AMC, forecast rate)."),
    code("rep, rep_tr = replay(panel, snaps, dist, pd.date_range('2019-01-01', '2019-06-01', freq='MS'), PlanSettings())\n"
         "rep[['origin','transfers','units','prevented_months','caused_months','donor_safe_rate','idle_units_moved','median_km']]"),
    code("t = rep.sum(numeric_only=True)\n"
         "print(f\"Stock-out months prevented: {int(t.prevented_months)} | risked at donors (worst case): {int(t.caused_months)} | ratio {t.prevented_months/t.caused_months:.1f}:1\")\n"
         "print(f\"Units moved: {int(t.units):,}, of which {t.idle_units_moved/t.units:.0%} the donor never needed in the next 3 months\")\n"
         "print(f\"Donor clinics never affected: {rep.donor_safe_rate.mean():.0%} · median trip {rep_tr.km.median():.0f} km\")"),
    code("rows = []\nfor keep in [6, 9, 12]:\n    r, _ = replay(panel, snaps, dist, pd.date_range('2019-01-01', '2019-06-01', freq='MS'), PlanSettings(donor_keep_months=keep))\n"
         "    s = r.sum(numeric_only=True); rows.append(dict(donor_keeps_months=keep, units=int(s.units), prevented=int(s.prevented_months), caused=int(s.caused_months), donors_unaffected=round(r.donor_safe_rate.mean(), 3)))\n"
         "pd.DataFrame(rows)  # the safety/impact trade-off a ministry can tune"),
    md("## 6. Limitations and next steps\n- No expiry dates in this extract: expiry risk uses months-of-stock as a proxy. With batch expiry data the optimiser can prioritise soonest-to-expire stock.\n"
       "- Distances are straight-line; swap for road travel times.\n- 'Caused' assumes donors get no extra resupply (worst case).\n"
       "- Same pipeline applies to essential medicines, vaccines and lab reagents in any eLMIS (e.g. Nigeria's NHLMIS)."),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
nbf.write(nb, ROOT / "notebooks" / "ShelfLife_analysis.ipynb")
print("written")
