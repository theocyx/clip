"""Accroche des 2 premières secondes : ouvertures variées par clip, jugées sur la rétention, la meilleure favorisée."""
import random
from collections import Counter

from app import experiments, learning
from app.config import get_settings
from app.models import PostStat
from app.pipeline import engage, process

from .test_continuous import _seed


def test_opening_varies_per_clip_until_measured(monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "experiment_rate", 0.0)
    rng = random.Random(3)
    picks = Counter(experiments.choose("clip", rng=rng, perf={})["opening"] for _ in range(40))
    assert set(picks) == set(experiments.OPENINGS)  # rien de mesuré : toutes les ouvertures sont essayées
    monkeypatch.setattr(cfg, "opening_test", False)
    assert experiments.choose("clip", rng=rng, perf={})["opening"] == "titre"  # coupé : texte choc seul


def test_least_tested_opening_first(monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "experiment_rate", 0.0)
    rows = [({"opening": v}, 0.5) for v in ("titre", "pic", "zoom") for _ in range(2)]
    perf = _seed({}, rows, "open:least")
    picks = {experiments.choose("clip", rng=random.Random(s), perf=perf)["opening"] for s in range(10)}
    assert picks == {"question"}


def test_best_opening_favoured_on_retention(monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "experiment_rate", 0.0)
    monkeypatch.setattr(cfg, "opening_min", 3)
    monkeypatch.setattr(cfg, "opening_explore", 0.2)
    rows = [({"opening": v}, 0.5) for v in experiments.OPENINGS for _ in range(3)]
    perf = _seed({}, rows, "open:best")
    ids = list(perf)
    # même performance générale, mais les clips « début sur le pic » retiennent bien mieux
    hook = {cid: (0.95 if i // 3 == 1 else 0.3) for i, cid in enumerate(ids)}
    monkeypatch.setattr(learning, "hook_scores", lambda perf=None: hook)
    table = experiments.results("clip", perf)
    assert table["opening"]["pic"] == [0.95] * 3
    picks = Counter(experiments.choose("clip", rng=random.Random(s), perf=perf)["opening"] for s in range(200))
    assert picks.most_common(1)[0][0] == "pic" and 0.7 < picks["pic"] / 200 < 0.9
    assert len(picks) > 1  # on continue d'essayer les autres
    assert any("Accroche" in x and "début sur le pic" in x for x in experiments.insights(perf))


def test_opening_alone_does_not_count_as_the_one_trial(monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "experiment_rate", 1.0)
    specs = {f: s for f, s in experiments.factors("clip").items() if not s.get("bandit")}
    for seed in range(10):
        exp = experiments.choose("clip", rng=random.Random(seed), perf={})
        assert exp["opening"] in experiments.OPENINGS
        assert sum(exp[f] != s["default"] for f, s in specs.items()) == 1


def test_hook_scores_rank_retention_first(monkeypatch):
    def st(views, pct):
        return PostStat(post_id=1, views=views, avg_view_pct=pct)

    rows = {"youtube": [(1, st(1000, 40)), (2, st(1000, 95)), (3, st(1200, 60)), (4, st(5, 99))],
            "tiktok": [(5, st(900, None))]}
    monkeypatch.setattr(learning, "_rows_at_age", lambda: rows)
    got = learning.hook_scores({5: 0.42, 1: 0.9})
    assert got[2] > got[3] > got[1]  # rétention d'abord
    assert 4 not in got  # trop peu de vues
    assert got[5] == 0.42  # pas de rétention (TikTok) : performance générale


class _M:
    def __init__(self, hook="Il fonce dans le mur 😭", question="T'aurais survécu toi ?", peak=30.0):
        self.hook, self.features = hook, {"question": question, "peak": peak}


def _segments():
    return [{"start": t, "end": t + 1, "words": [{"start": t, "end": t + 0.8, "word": "mot"}]}
            for t in range(0, 40)]


def test_plan_opening_falls_back_to_shock_text():
    seg = _segments()
    tease, used, q = process.plan_opening("pic", seg, _M(), 0.0, 40.0)
    assert used == "pic" and tease and tease[0] >= 28
    assert process.plan_opening("pic", seg, _M(peak=None), 0.0, 40.0) == (None, "titre", "")
    assert process.plan_opening("question", seg, _M(), 0.0, 40.0) == (None, "question", "T'aurais survécu toi ?")
    assert process.plan_opening("question", seg, _M(question="ok"), 0.0, 40.0)[1] == "titre"
    assert process.plan_opening("zoom", seg, _M(), 0.0, 40.0) == (None, "zoom", "")
    assert process.plan_opening("titre", seg, _M(), 0.0, 40.0) == (None, "titre", "")


def test_opening_question_prefers_a_question_hook():
    assert engage.opening_question("Il va vraiment sauter du pont ? 😱", "Team lui ?") == \
        "Il va vraiment sauter du pont ?"
    assert engage.opening_question("Il saute du pont 😱", "T'aurais sauté du pont toi") == "T'aurais sauté du pont toi ?"
    assert engage.opening_question("Il saute", "Une question beaucoup trop longue pour tenir dans le début ?") == ""


def test_opening_zoom_merges_with_reaction_zoom(monkeypatch):
    monkeypatch.setattr(get_settings(), "opening_zoom_seconds", 1.8)
    assert process.opening_zoom(None) == [(0.0, 1.8)]
    assert process.opening_zoom([(1.5, 3.0)]) == [(0.0, 3.0)]
    assert process.opening_zoom([(10.0, 11.4)]) == [(0.0, 1.8), (10.0, 11.4)]


def test_exp_records_what_was_really_done():
    exp = {"zoom": "on", "opening": "pic", "pop": "on"}
    assert process.exp_of(exp, False, "titre") == {"zoom": "off", "opening": "titre", "pop": "on"}
    assert "opening" not in process.exp_of(exp, True, "")  # partie 2 : pas d'accroche
