"""Load the USAID Côte d'Ivoire eLMIS extract and turn it into a clean monthly panel."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Short, readable names for the 11 products (official names are long French SKUs)
SHORT_NAMES = {
    "AS17005": "Female condom",
    "AS46000": "Male condom",
    "AS27139": "Emergency pill (Levonorgestrel)",
    "AS27137": "Implant (Jadelle)",
    "AS27138": "Implant (Implanon)",
    "AS21126": "Injectable (Sayana Press)",
    "AS27133": "Injectable (Depo-Provera)",
    "AS27134": "Injectable (Noristerat)",
    "AS42018": "IUD (Copper T)",
    "AS27000": "Oral pill (Microgynon)",
    "AS27132": "Oral pill (Microlut)",
}


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    logistics = pd.read_csv(RAW / "contraceptive_logistics_data.csv")
    sites = pd.read_csv(RAW / "service_delivery_site_data.csv")
    products = pd.read_csv(RAW / "product.csv")
    products["product_name"] = products["product_name"].str.strip()
    products["short_name"] = products["product_code"].map(SHORT_NAMES)
    return logistics, sites, products


def build_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (panel, sites, products).

    The panel has one row per site x product x month between the first and last month
    that pair ever reported. Months a site did not report are kept as NaN rows
    (not zeros) so lag features stay aligned in time.
    """
    logistics, sites, products = load_raw()
    df = logistics.copy()
    df["date"] = pd.to_datetime(dict(year=df.year, month=df.month, day=1))

    # complete grid per pair between first and last report
    spans = df.groupby(["site_code", "product_code"])["date"].agg(["min", "max"]).reset_index()
    rows = []
    for r in spans.itertuples(index=False):
        for d in pd.date_range(r.min, r.max, freq="MS"):
            rows.append((r.site_code, r.product_code, d))
    grid = pd.DataFrame(rows, columns=["site_code", "product_code", "date"])

    cols = [
        "site_code", "product_code", "date", "stock_initial", "stock_received",
        "stock_distributed", "stock_adjustment", "stock_end",
        "average_monthly_consumption", "stock_stockout_days", "stock_ordered",
    ]
    panel = grid.merge(df[cols], on=["site_code", "product_code", "date"], how="left")
    panel["reported"] = panel["stock_end"].notna()
    panel = panel.merge(
        sites.rename(columns={"site_region": "region", "site_district": "district"}),
        on="site_code", how="left",
    )
    panel = panel.merge(products[["product_code", "product_type", "short_name"]], on="product_code", how="left")
    panel = panel.sort_values(["site_code", "product_code", "date"]).reset_index(drop=True)

    amc = panel["average_monthly_consumption"]
    # months of stock on hand, using the system's own average monthly consumption
    panel["months_of_stock"] = np.where(amc > 0, panel["stock_end"] / amc.replace(0, np.nan), np.nan)
    # a stock-out = the clinic normally dispenses this product but ended the month with none,
    # or it recorded stock-out days
    panel["stockout"] = panel["reported"] & (
        ((panel["stock_end"] == 0) & (amc > 0)) | (panel["stock_stockout_days"] > 0)
    )
    return panel, sites, products


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def distance_matrix(sites: pd.DataFrame) -> pd.DataFrame:
    lat = sites["site_latitude"].to_numpy()
    lon = sites["site_longitude"].to_numpy()
    m = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    return pd.DataFrame(m, index=sites["site_code"], columns=sites["site_code"])
