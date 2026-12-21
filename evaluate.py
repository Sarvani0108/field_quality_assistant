"""Evaluation harness: retrieval (hit@k, precision@k, MRR) per mode, refusal behavior, classifier fairness check.
Ground truth comes from the synthetic `issue_tag` column, so numbers are a pipeline sanity check, NOT a real-world result."""
from __future__ import annotations
import json
import sys
import numpy as np
from .engine import Engine
from .classify import train_component_classifier

ANSWERABLE = {
    "battery_drain": ["car battery goes flat overnight", "vehicle will not start after parking, battery dead"],
    "brake_noise": ["brakes grinding and squealing", "worn brake pads and vibrating pedal"],
    "engine_stall": ["engine cuts out while driving", "motor stalls at traffic lights"],
    "oil_leak": ["oil leak under the car", "burning oil smell from gasket"],
    "transmission_jerk": ["gearbox shifts roughly and jerks", "delayed engagement into drive"],
    "steering_noise": ["clunk when turning steering wheel", "steering pulls to one side"],
    "airbag_light": ["airbag warning light on", "occupant sensor fault SRS"],
    "infotainment_freeze": ["screen freezes and reboots", "navigation display black"],
    "ac_failure": ["air conditioning not cold", "compressor failure no cooling"],
    "adas_false_brake": ["phantom braking emergency brake for no reason", "cruise control brakes hard unexpectedly"],
    "tire_wear": ["tires wearing unevenly", "tire pressure sensor keeps failing"],
    "charging_fault": ["will not fast charge", "charging interrupted onboard charger error"],
}
UNANSWERABLE = ["how do I bake sourdough bread", "what is the stock price of Tesla", "best hiking trails in Bavaria",
                "who won the football world cup", "recipe for chocolate cake"]


def run(path: str | None = None, k: int = 5) -> dict:
    eng = Engine(path)
    tags = eng.df["issue_tag"].to_numpy() if "issue_tag" in eng.df else None
    if tags is None:
        raise SystemExit("Evaluation needs the synthetic sample (issue_tag column).")
    res = {"n_records": len(eng.df), "k": k, "retrieval": {}}
    for mode in ("bm25", "dense", "hybrid"):
        hit, prec, rr, n = 0, [], [], 0
        for tag, qs in ANSWERABLE.items():
            for q in qs:
                out = eng.retriever.search(q, k=k, mode=mode)
                rel = [tags[h["idx"]] == tag for h in out["hits"]]
                hit += any(rel); prec.append(np.mean(rel)); n += 1
                rr.append(next((1 / (i + 1) for i, r in enumerate(rel) if r), 0.0))
        res["retrieval"][mode] = dict(hit_at_k=round(hit / n, 3), precision_at_k=round(float(np.mean(prec)), 3), mrr=round(float(np.mean(rr)), 3))
    ref_un = np.mean([eng.ask(q)["refused"] for q in UNANSWERABLE])
    ref_an = np.mean([eng.ask(q)["refused"] for qs in ANSWERABLE.values() for q in qs])
    res["refusal"] = dict(correct_refusal_rate_on_unanswerable=round(float(ref_un), 3), false_refusal_rate_on_answerable=round(float(ref_an), 3))
    _, clf = train_component_classifier(eng.df)
    res["classifier"] = clf
    em = eng.emerging()
    res["emerging_top3"] = em.head(3)[["make", "model", "component", "growth_ratio"]].to_dict("records")
    return res


if __name__ == "__main__":
    r = run(sys.argv[1] if len(sys.argv) > 1 else None)
    print(json.dumps(r, indent=2, default=str))
    with open("results/eval.json", "w") as f:
        json.dump(r, f, indent=2, default=str)
