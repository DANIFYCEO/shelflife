# ShelfLife: move medicine before it expires

**10Alytics Global Hackathon 2026 · SDG 12 (Responsible Consumption & Production) · Health track**

In public health systems, one clinic can have medicine expiring on its shelf while a clinic down the road has run out of the same thing. That one problem causes both waste and stock-outs, and it leads to extra spending on new stock.

ShelfLife forecasts how much each clinic will use, finds the clinics holding stock they won't use and the clinics about to run out, then plans the shortest transfers between them. Each transfer becomes a one-line instruction, in French or English, that a district pharmacist can forward on WhatsApp.

> **Live app:** https://shelflife-ai.streamlit.app/ · **Code:** https://github.com/DANIFYCEO/shelflife · **Demo video:** [watch (92 s)](https://cdn.jsdelivr.net/gh/DANIFYCEO/shelflife@dc85ebe/docs/shelflife_demo.mp4) · **Pitch deck:** [docs/ShelfLife_pitch_deck.pdf](docs/ShelfLife_pitch_deck.pdf)

[![ShelfLife live app: transfer plan map](docs/screenshot.png)](https://shelflife-ai.streamlit.app/)

## What we found (real data, no simulation)

Data: USAID Intelligent Forecasting Challenge, Côte d'Ivoire eLMIS extract. It covers **156 public clinics** and **11 contraceptive products** across **38,842 monthly stock reports** from Jan 2016 to Sep 2019, with real GPS coordinates for every clinic.

| | |
|---|---|
| Stock-outs recorded, 2016–2019 | **4,045** |
| …where a clinic **within 100 km had surplus of the same product that same month** | **3,019 (75%)** |
| Clinic-product lines holding >12 months of stock (Sep 2019) | 72 |
| Lines holding stock with **zero** recorded use (Sep 2019) | 121 lines · 6,508 units |

So most stock-outs here weren't caused by a lack of supply. The supply was in the wrong clinic.

## Results

**Forecast** (3-month demand, tested on Jan–Jun 2019, which the model never saw):

| Method | Error (WAPE) |
|---|---|
| **ShelfLife (LightGBM + AMC ensemble)** | **43.2%** |
| eLMIS average monthly consumption (what the system uses today) | 49.7% |
| 3-month moving average | 49.7% |
| Same as last month | 63.6% |

That's **13% lower error** than the method the system uses today, and 32% lower than "same as last month".

**Impact.** We replayed Jan–Jun 2019 month by month. Each month we planned using only what was known at the time, then ran the next 3 months of *actual* deliveries, adjustments and consumption with our transfers added:

| | |
|---|---|
| Stock-out months **prevented** at receiving clinics | **341** |
| Stock-out months risked at donor clinics (worst case, assuming no extra resupply) | 60 (**5.7 prevented for every 1 risked**) |
| Units moved | 16,287 |
| …of which the donor clinic never needed in the next 3 months | **87%** |
| Donor clinics never affected | 91% |
| Median trip | 40 km |

All settings can be changed in the app. If donors keep fewer months of stock, more stock-outs get prevented but more donors are put at risk. The notebook shows this trade-off.

## How it works

1. **Forecast:** LightGBM (Poisson loss, built for lumpy, often-zero demand) predicts each clinic's use of each product over the next 3 months, blended with the eLMIS's own average monthly consumption.
2. **Flag:** a clinic is *short* if its stock won't cover the forecast. It has *surplus* if it holds more than 9 months of its own use, measured on whichever is higher of forecast or recorded consumption, so busy clinics are never stripped.
3. **Optimise:** for each product, a linear program (SciPy / HiGHS) matches surplus to need and minimises kilometres travelled. Trips are capped at 150 km.
4. **Act:** each transfer becomes a plain instruction in English or French. With a `GROQ_API_KEY` or `OPENAI_API_KEY`, an LLM can bundle them into one WhatsApp message.

## Run it

```bash
pip install -r requirements-build.txt
python build.py                 # runs the whole pipeline on the real data (~20 s), writes data/processed/
streamlit run app.py            # opens the app
python notebooks/make_notebook.py   # re-executes the analysis notebook
```

The app only needs `requirements.txt`, because the processed data is committed.

### Deploy (Streamlit Community Cloud, free)
1. Push this folder to a **public** GitHub repo.
2. Go to share.streamlit.io → **Create app**, then pick the repo, branch `main`, and file `app.py`. Under Advanced settings, choose Python 3.12.
3. Optional: add `GROQ_API_KEY` under **Secrets** to switch on the AI message writer.

## Repo layout

```
app.py                      Streamlit app
build.py                    full pipeline → data/processed/ + models/
shelflife/data.py           load + clean eLMIS data, clinic distances
shelflife/forecast.py       features, LightGBM model, baselines, evaluation
shelflife/optimise.py       transfer planner (linear program)
shelflife/analysis.py       headline stats + 2019 replay against real records
shelflife/messages.py       pharmacist instructions (EN/FR) + optional LLM
notebooks/                  ShelfLife_analysis.ipynb (executed) + generator
data/raw/                   original USAID files
data/processed/             outputs the app reads
docs/                       pitch deck (PDF), demo video, screenshot, proposal, impact assessment, deck outline, demo script
```

## Limitations

- The extract has **no expiry dates**, so expiry risk is measured with months of stock on hand. With batch expiry data, the optimiser can move the soonest-to-expire stock first.
- Distances are straight-line, not road travel times.
- In a month when a clinic was out of stock, its true demand is unknown, so the replay estimates it as the higher of its recorded average and our forecast.

## Where this goes next

The same pipeline works for essential medicines, vaccines and lab reagents in any eLMIS, including Nigeria's NHLMIS. It needs a monthly stock report per facility, which most national systems already collect.

## Team

**Matched Team 297:** David Ndolo · Michael Okosun · Azogu Joseph

Data: USAID Intelligent Forecasting Challenge (2020), Côte d'Ivoire eLMIS extract, as distributed with the competition.
