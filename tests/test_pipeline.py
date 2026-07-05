from src.baseline import build_pipeline
from src.llm import _match


def test_match_normalises_reply():
    labs = ["pneumonia", "common cold", "gastroesophageal reflux disease"]
    assert _match("pneumonia", labs) == "pneumonia"
    assert _match("Pneumonia.", labs) == "pneumonia"
    assert _match("the diagnosis is common cold", labs) == "common cold"


def test_match_unmatched_returns_raw():
    labs = ["pneumonia", "common cold"]
    assert _match("something else", labs) == "something else"


def test_build_pipeline_has_expected_steps():
    steps = dict(build_pipeline().named_steps)
    assert "tfidf" in steps
    assert "clf" in steps
