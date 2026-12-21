"""Emerging-issue detection: complaint volume growth per (make, model, component) + text themes."""
from __future__ import annotations
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


def _themes(texts: list[str], n_terms: int = 5) -> list[str]:
    if len(texts) < 5:
        return []
    v = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    try:
        X = v.fit_transform(texts)
    except ValueError:
        return []
    km = KMeans(n_clusters=1, n_init=3, random_state=0).fit(X)
    terms = v.get_feature_names_out()
    return [terms[i] for i in km.cluster_centers_[0].argsort()[::-1][:n_terms]]


def detect_emerging(df: pd.DataFrame, recent_quarters: int = 4, min_recent: int = 15, min_ratio: float = 2.0) -> pd.DataFrame:
    d = df.dropna(subset=["faildate"]).copy()
    d["q"] = d["faildate"].dt.to_period("Q")
    cutoff = d["q"].max() - recent_quarters + 1
    d["recent"] = d["q"] >= cutoff
    out = []
    for (mk, mo, comp), g in d.groupby(["make", "model", "component"]):
        recent, base = int(g["recent"].sum()), int((~g["recent"]).sum())
        base_quarters = max(1, g.loc[~g["recent"], "q"].nunique())
        base_rate = base / base_quarters
        recent_rate = recent / recent_quarters
        ratio = recent_rate / max(base_rate, 1.0)
        if recent >= min_recent and ratio >= min_ratio:
            out.append(dict(make=mk, model=mo, component=comp, recent_count=recent, baseline_per_quarter=round(base_rate, 2),
                            recent_per_quarter=round(recent_rate, 2), growth_ratio=round(ratio, 2),
                            themes=", ".join(_themes(g.loc[g["recent"], "narrative"].tolist()))))
    cols = ["make", "model", "component", "recent_count", "baseline_per_quarter", "recent_per_quarter", "growth_ratio", "themes"]
    return pd.DataFrame(out, columns=cols).sort_values("growth_ratio", ascending=False).reset_index(drop=True)
