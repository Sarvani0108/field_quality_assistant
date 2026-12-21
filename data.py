"""Data loading. Supports (a) the NHTSA complaints flat file and (b) a normalized CSV."""
from __future__ import annotations
import pandas as pd

# Column positions in NHTSA's tab-delimited FLAT_CMPL file (no header row).
# Verify against NHTSA's "Complaints_Definition" doc for the file version you download.
NHTSA_COLS = {0: "cmplid", 3: "make", 4: "model", 5: "year", 7: "faildate", 11: "compdesc", 19: "narrative"}


def load_nhtsa_flat(path: str) -> pd.DataFrame:
    idx = sorted(NHTSA_COLS)
    df = pd.read_csv(path, sep="\t", header=None, usecols=idx, names=[NHTSA_COLS[i] for i in idx],
                     dtype=str, encoding="latin-1", quoting=3, on_bad_lines="skip")
    return df


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["narrative"] = df["narrative"].fillna("").astype(str).str.strip()
    df = df[df["narrative"].str.len() > 20]
    df["make"] = df["make"].astype(str).str.upper().str.strip()
    df["model"] = df["model"].astype(str).str.upper().str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df[df["year"].between(1990, 2100)]
    df["year"] = df["year"].astype(int)
    df["faildate"] = pd.to_datetime(df["faildate"], format="%Y%m%d", errors="coerce")
    df["component"] = (df["compdesc"].fillna("UNKNOWN").astype(str).str.split(":").str[0].str.strip().str.title())
    return df.reset_index(drop=True)


def load_dataset(path: str, makes: list[str] | None = None) -> pd.DataFrame:
    if path.lower().endswith((".txt", ".tsv")):
        df = load_nhtsa_flat(path)
    else:
        df = pd.read_csv(path, dtype={"cmplid": str, "faildate": str})
    df = normalize(df)
    if makes:
        df = df[df["make"].isin([m.upper() for m in makes])].reset_index(drop=True)
    return df
