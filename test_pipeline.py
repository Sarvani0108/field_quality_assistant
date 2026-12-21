from fqa.engine import Engine
from fqa.synthetic import generate
from fqa.classify import train_component_classifier
import pandas as pd, pytest


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "c.csv"
    generate(1500).to_csv(p, index=False)
    return Engine(str(p))


def test_retrieval_finds_relevant(eng):
    r = eng.ask("battery drains overnight and car will not start")
    assert not r["refused"] and r["sources"]
    assert any("BATTERY" in s["narrative"] for s in r["sources"])


def test_refuses_out_of_domain(eng):
    assert eng.ask("how do I bake sourdough bread")["refused"]


def test_filters_applied(eng):
    r = eng.ask("brake noise", make="porsche")
    assert all(s["make"] == "PORSCHE" for s in r["sources"])


def test_emerging_detects_planted_issue(eng):
    em = eng.emerging()
    assert not em.empty
    assert ((em["make"] == "AUDI") & (em["model"] == "E-TRON") & (em["component"] == "Electrical System")).any()


def test_classifier_runs(eng):
    _, m = train_component_classifier(eng.df)
    assert m["macro_f1"] > 0.8
