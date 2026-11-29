# ShelfLife: project proposal

**Track:** Health · **SDG 12:** Responsible consumption and production (target 12.3/12.5: less waste, more efficient use of resources)

## Problem
The Health track asks how providers can make essential supplies more available while cutting wastage and unnecessary procurement. In practice, stock in a public network gets stuck in the wrong place. One clinic holds a year's worth of a product that will expire on its shelf, while a clinic 30 km away runs out. The usual fix is to buy more, which adds cost, adds emissions from manufacturing and shipping, and still leaves stock expiring somewhere else.

We checked this on real data from Côte d'Ivoire's public health system (USAID eLMIS extract, 156 clinics, 11 contraceptive products, Jan 2016–Sep 2019). Of **4,045 stock-outs, 3,019 (75%) happened while a clinic within 100 km held surplus of the same product that same month.**

## Objectives
1. Forecast each clinic's demand for each product over the next 3 months more accurately than the rule the system uses today.
2. Find, every month, the stock that won't be used where it sits and the clinics that will run out.
3. Plan the shortest set of transfers that covers the most need without putting donor clinics at risk.
4. Give pharmacists plain instructions they can act on (in French, since it's a francophone system).
5. Measure the impact on real records rather than with assumptions.

## Solution
- **Forecast:** LightGBM (Poisson loss) blended with the eLMIS average monthly consumption. On held-out 2019 data it cuts error by 13% compared with the current rule.
- **Optimise:** a per-product linear program (SciPy/HiGHS). It minimises kilometres, caps trips at 150 km, and makes sure donors always keep at least 9 months of their own use.
- **Act:** a Streamlit app with a map of clinics and transfer arcs, a ranked list of EN/FR instructions, a CSV export and an optional LLM message writer.
- **Prove:** a 2019 replay that adds the planned transfers to the real deliveries and consumption records. It found 341 stock-out months prevented against 60 risked at donors.

## Users
District pharmacists and logistics officers (daily), and national supply-chain units and programme managers (monthly planning).

## Scale
Any eLMIS that collects monthly facility stock reports (OpenLMIS, DHIS2 logistics, Nigeria's NHLMIS) can feed it. The same pipeline works for essential medicines, vaccines and lab reagents.
