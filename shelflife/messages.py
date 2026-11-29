"""Plain-language transfer instructions for pharmacists (English + French; Côte d'Ivoire is francophone).

Works with no API key (templates). If GROQ_API_KEY or OPENAI_API_KEY is set, `ai_rewrite` turns a
batch of transfers into a friendlier WhatsApp-style message with an LLM.
"""
from __future__ import annotations

import os

import pandas as pd
import requests


FR_TYPES = {"Health Center": "Centre de santé", "Hospital": "Hôpital",
            "University Hospital/National Institute": "CHU/Institut national"}


def site_label(code: str, sites: pd.DataFrame, lang: str = "en") -> str:
    r = sites.loc[code]
    kind = FR_TYPES.get(r["site_type"], r["site_type"]) if lang == "fr" else r["site_type"]
    return f"{kind} {code} ({str(r['site_district']).title()})"


def instruction(t: pd.Series, sites: pd.DataFrame, lang: str = "en") -> str:
    src, dst = site_label(t["from_site"], sites, lang), site_label(t["to_site"], sites, lang)
    weeks = t.get("receiver_weeks_left")
    keep = t.get("donor_months_after")
    if lang == "fr":
        s = f"{src} : envoyer {t['units']} × {t['product']} à {dst}, à {t['km']:.0f} km."
        if pd.notna(weeks) and weeks < 0.5:
            s += " Ils sont déjà en rupture de stock."
        elif pd.notna(weeks):
            s += f" Ils n'ont plus qu'environ {weeks:.0f} semaine(s) de stock."
        if pd.notna(keep):
            s += f" Il vous restera environ {keep:.0f} mois de stock."
        return s
    s = f"{src}: send {t['units']} × {t['product']} to {dst}, {t['km']:.0f} km away."
    if pd.notna(weeks) and weeks < 0.5:
        s += " They are already out of stock."
    elif pd.notna(weeks):
        s += f" They have about {weeks:.0f} week(s) of stock left."
    if pd.notna(keep):
        s += f" You will still keep about {keep:.0f} months of stock."
    return s


def ai_available() -> bool:
    return bool(os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY"))


def ai_rewrite(lines: list[str], lang: str = "en") -> str:
    """Rewrite a batch of instructions as one short, warm message to a district pharmacist."""
    if os.getenv("GROQ_API_KEY"):
        url, key, model = "https://api.groq.com/openai/v1/chat/completions", os.environ["GROQ_API_KEY"], "llama-3.1-8b-instant"
    else:
        url, key, model = "https://api.openai.com/v1/chat/completions", os.environ["OPENAI_API_KEY"], "gpt-4o-mini"
    language = "French" if lang == "fr" else "English"
    prompt = (
        f"Write one short WhatsApp message in {language} to a district pharmacist asking them to arrange these "
        "stock transfers between clinics before the stock expires or the receiving clinic runs out. Keep every "
        "number exactly as given, use a short bullet per transfer, be warm and brief, no emojis.\n\n" + "\n".join(lines)
    )
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, timeout=30, json={
        "model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.3,
    })
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]
