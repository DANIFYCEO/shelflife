# Impact assessment

All figures come from `data/processed/summary.json`, produced by `python build.py` on the real USAID Côte d'Ivoire eLMIS extract. Nothing is simulated except one quantity, explained under Method.

## Baseline: how big is the problem?
| Metric | Value |
|---|---|
| Stock-outs (clinic × product × month), Jan 2016 – Sep 2019 | 4,045 |
| Stock-outs with same-product surplus (>6 months of stock) ≤100 km away, same month | 3,019 (75%) |
| Clinic-product lines holding >12 months of stock, Sep 2019 | 72 |
| Lines holding stock with zero recorded consumption, Sep 2019 | 121 (6,508 units) |

## Forecast accuracy (hold-out: Jan–Jun 2019 origins; model trained on data to Dec 2018)
| Method | WAPE |
|---|---|
| ShelfLife (LightGBM + AMC) | 43.2% |
| eLMIS AMC (current practice) | 49.7% |
| Same as last month | 63.6% |

## Operational impact (replay, Jan–Jun 2019)
| Metric | Value |
|---|---|
| Transfers planned | 1,185 |
| Units moved | 16,287 |
| Stock-out months prevented at receivers | **341** |
| Stock-out months risked at donors (worst case) | 60 |
| Prevented : risked | 5.7 : 1 |
| Units moved that the donor never needed in the next 3 months | 87% (14,121 units) |
| Donor clinics never affected | 91% |
| Median trip | 40 km |

## Environmental and economic angle (SDG 12)
- **Less waste:** 87% of moved units were stock the donor didn't touch for at least 3 months. These are the units that age towards expiry on a shelf.
- **Less unnecessary procurement:** each unit moved is a unit that doesn't need to be bought, packed or shipped from abroad to cover a stock-out.
- **Short trips:** the median transfer is 40 km, mostly within the same district. Transport emissions are small compared with what a new international order involves.

## Method
For each month from Jan to Jun 2019, we plan using only data available up to that month. We then step through the next 3 months of real records (stock received, adjustments, units dispensed) with the planned transfers added:
- **Receiver:** a stock-out month counts as *prevented* if the receiver's replayed stock stays above zero in a month it really ran out.
- **Donor:** a month counts as *risked* if the donor's real end-of-month stock minus what it gave away falls to zero in a month it really had stock. This assumes no extra resupply, so it's a worst case.
- **The one estimate:** in a month a clinic was out of stock, its true demand is unknown, because nothing could be dispensed. We use the higher of its recorded average monthly consumption and our forecast rate.

## Limitations
- No expiry dates in the extract, so months of stock is used as a proxy for expiry risk.
- Straight-line distances.
- The data covers contraceptives only. The method doesn't depend on the product type.
