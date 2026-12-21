"""Answer generation. Uses a local LLM via Ollama if FQA_LLM is set, otherwise an extractive cited summary.
In both cases the answer is built ONLY from retrieved records, and the system refuses when support is weak."""
from __future__ import annotations
import os
from collections import Counter
import requests

NOT_FOUND = "Not found in the indexed sources. No complaint records closely match this question."


def _prompt(query: str, ctx: list[dict]) -> str:
    srcs = "\n".join(f"[{i+1}] ({c['make']} {c['model']} {c['year']}, {c['component']}) {c['narrative']}" for i, c in enumerate(ctx))
    return ("You are a vehicle field-quality assistant. Answer ONLY from the sources below. "
            "Cite sources like [1]. If the sources do not answer the question, reply exactly: "
            f"'{NOT_FOUND}'\n\nSOURCES:\n{srcs}\n\nQUESTION: {query}\nANSWER:")


def _extractive(query: str, ctx: list[dict]) -> str:
    comps = Counter(c["component"] for c in ctx)
    models = Counter(f"{c['make']} {c['model']}" for c in ctx)
    head = (f"Top matches concentrate on **{comps.most_common(1)[0][0]}** "
            f"(most affected: {', '.join(m for m, _ in models.most_common(3))}).")
    lines = [f"- [{i+1}] {c['make']} {c['model']} {c['year']}: {c['narrative'][:160]}" for i, c in enumerate(ctx)]
    return head + "\n" + "\n".join(lines)


def answer(query: str, ctx: list[dict], refused: bool) -> dict:
    if refused or not ctx:
        return dict(answer=NOT_FOUND, backend="refusal", citations=[])
    model = os.getenv("FQA_LLM")
    if model:
        try:
            r = requests.post(os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate"),
                              json=dict(model=model, prompt=_prompt(query, ctx), stream=False), timeout=120)
            r.raise_for_status()
            return dict(answer=r.json()["response"].strip(), backend=f"ollama:{model}", citations=[c["cmplid"] for c in ctx])
        except Exception as e:  # fall back, never fail silently about it
            txt = _extractive(query, ctx)
            return dict(answer=txt, backend=f"extractive (ollama failed: {type(e).__name__})", citations=[c["cmplid"] for c in ctx])
    return dict(answer=_extractive(query, ctx), backend="extractive", citations=[c["cmplid"] for c in ctx])
