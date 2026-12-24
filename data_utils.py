"""Shared data loading / cleaning for the COMPAS project."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_FILE = ROOT / "data" / "cox-violent-parsed_filt.csv"
MODEL_DIR = ROOT / "models"

NUM = ["age", "juv_fel_count", "juv_misd_count", "juv_other_count", "priors_count"]
CAT = ["sex", "charge_degree", "charge_group"]
RACE = ["race"]
RACES = ["African-American", "Caucasian", "Hispanic", "Other", "Asian", "Native American"]
CHARGE_GROUPS = ["No charge listed", "Assault / Battery", "Drugs", "Theft / Burglary",
                 "Driving offence", "Weapons", "Fraud / Forgery", "Other"]

TARGETS = {  # name -> (column, kind)
    "recid": ("recid_2y", "clf"),
    "violent": ("violent_2y", "clf"),
    "risk_level": ("risk_level", "multi"),
    "decile": ("decile_score", "reg"),
}


def charge_group(desc) -> str:
    if pd.isna(desc) or str(desc).strip().lower() in ("", "arrest case no charge"):
        return "No charge listed"
    s = str(desc).lower()
    rules = [("Assault / Battery", ["batter", "assault", "domestic", "murder", "homicide", "robb", "kidnap", "stalk"]),
             ("Drugs", ["cocaine", "cannabis", "drug", "heroin", "narcotic", "controlled", "marijuana", "oxycodone", "paraphernalia", "meth"]),
             ("Theft / Burglary", ["theft", "burglar", "larceny", "shoplift", "trespass", "stolen"]),
             ("Driving offence", ["driving", "dui", "license", "vehicle", "dwls", "tag", "reckless"]),
             ("Weapons", ["weapon", "firearm", "gun", "carry"]),
             ("Fraud / Forgery", ["fraud", "forg", "counterfeit", "worthless", "uttering", "false"])]
    for name, keys in rules:
        if any(k in s for k in keys):
            return name
    return "Other"


def risk_level(decile: float) -> str:
    return "Low" if decile <= 4 else ("Medium" if decile <= 7 else "High")


def load_clean() -> pd.DataFrame:
    """One row per person. Two-year outcomes are measured from the screening date."""
    d = pd.read_csv(DATA_FILE)
    d = d[d["id"].notna()].copy()                      # continuation rows have no id
    d = d[d["is_recid"] != -1]                          # outcome unknown
    d = d[d["decile_score"] >= 1]
    for c in ["screening_date", "r_offense_date", "vr_offense_date"]:
        d[c] = pd.to_datetime(d[c], dayfirst=True, errors="coerce")
    rd = (d["r_offense_date"] - d["screening_date"]).dt.days
    vd = (d["vr_offense_date"] - d["screening_date"]).dt.days
    d["recid_2y"] = ((d["is_recid"] == 1) & (rd <= 730)).astype(int)
    d["violent_2y"] = ((d["is_violent_recid"] == 1) & (vd <= 730)).astype(int)
    d["charge_degree"] = d["c_charge_degree"].fillna("(F3)").str.extract(r"\((\w)")[0].map({"F": "Felony", "M": "Misdemeanor"}).fillna("Felony")
    d["charge_group"] = d["c_charge_desc"].apply(charge_group)
    d["risk_level"] = d["decile_score"].apply(risk_level)
    d["race"] = d["race"].where(d["race"].isin(RACES), "Other")
    keep = ["age", "sex", "race", "juv_fel_count", "juv_misd_count", "juv_other_count", "priors_count",
            "charge_degree", "charge_group", "c_charge_desc", "decile_score", "v_decile_score", "score_text",
            "recid_2y", "violent_2y", "risk_level"]
    return d[keep].reset_index(drop=True)
