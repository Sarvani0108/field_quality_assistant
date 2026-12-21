from __future__ import annotations
import os
import numpy as np
import pandas as pd
from .data import load_dataset
from .retrieval import HybridRetriever
from .generate import answer as gen_answer
from .emerging import detect_emerging


class Engine:
    def __init__(self, path: str | None = None, dense: str | None = None):
        path = path or os.getenv("FQA_DATA", "data/sample/complaints_sample.csv")
        self.df = load_dataset(path)
        self.retriever = HybridRetriever(dense or os.getenv("FQA_DENSE", "lsa")).fit(self.df["narrative"].tolist())

    def mask(self, make=None, model=None, year_min=None, year_max=None, component=None) -> np.ndarray:
        m = np.ones(len(self.df), dtype=bool)
        if make: m &= (self.df["make"] == make.upper()).to_numpy()
        if model: m &= (self.df["model"] == model.upper()).to_numpy()
        if component: m &= (self.df["component"] == component).to_numpy()
        if year_min: m &= (self.df["year"] >= year_min).to_numpy()
        if year_max: m &= (self.df["year"] <= year_max).to_numpy()
        return m

    def ask(self, query: str, k: int = 5, mode: str = "hybrid", **filters) -> dict:
        res = self.retriever.search(query, k=k, allowed=self.mask(**filters), mode=mode)
        ctx = []
        for h in res["hits"]:
            r = self.df.iloc[h["idx"]]
            ctx.append(dict(cmplid=r["cmplid"], make=r["make"], model=r["model"], year=int(r["year"]),
                            component=r["component"], narrative=r["narrative"], score=round(h["score"], 4)))
        out = gen_answer(query, ctx, res["refused"])
        return dict(query=query, support=round(res["support"], 3), refused=res["refused"], sources=ctx, **out)

    def emerging(self, **kw) -> pd.DataFrame:
        return detect_emerging(self.df, **kw)
