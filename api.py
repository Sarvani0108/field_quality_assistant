from fastapi import FastAPI
from .engine import Engine

app = FastAPI(title="Field Quality Assistant")
engine = Engine()


@app.get("/health")
def health():
    return {"status": "ok", "records": len(engine.df)}


@app.get("/ask")
def ask(q: str, k: int = 5, make: str | None = None, model: str | None = None, year_min: int | None = None, year_max: int | None = None):
    return engine.ask(q, k=k, make=make, model=model, year_min=year_min, year_max=year_max)


@app.get("/emerging")
def emerging(recent_quarters: int = 4, min_recent: int = 15, min_ratio: float = 2.0):
    return engine.emerging(recent_quarters=recent_quarters, min_recent=min_recent, min_ratio=min_ratio).to_dict("records")
