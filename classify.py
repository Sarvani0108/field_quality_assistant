"""Component classifier (TF-IDF + logistic regression) with a per-make performance check."""
from __future__ import annotations
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


def train_component_classifier(df: pd.DataFrame, min_class: int = 20, seed: int = 0):
    counts = df["component"].value_counts()
    d = df[df["component"].isin(counts[counts >= min_class].index)]
    tr, te = train_test_split(d, test_size=0.25, random_state=seed, stratify=d["component"])
    pipe = make_pipeline(TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))
    pipe.fit(tr["narrative"], tr["component"])
    pred = pipe.predict(te["narrative"])
    te = te.assign(pred=pred)
    per_make = {m: round(f1_score(g["component"], g["pred"], average="macro"), 4)
                for m, g in te.groupby("make") if len(g) >= 20}
    metrics = dict(macro_f1=round(f1_score(te["component"], pred, average="macro"), 4),
                   per_make_macro_f1=per_make,
                   max_gap_between_makes=round(max(per_make.values()) - min(per_make.values()), 4) if per_make else None)
    return pipe, metrics
