"""Seuls les meilleurs moments sont montés, après la relecture de l'IA (disque et temps de calcul)."""
import json
from datetime import timedelta
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from app import curate, db, growth, pace, platforms
from app.config import get_settings
from app.models import Clip, ClipInfo, Post, Setting, Video, now
from app.pipeline import budget, cloud, highlights, llm, media, process, sponsor


@pytest.fixture
def clean(monkeypatch):
    def wipe():
        with db.session() as s:
            row = s.get(Setting, budget.KEY)
            if row:
                s.delete(row)
            for p in s.exec(budget.select(Post)).all():
                s.delete(p)
            for c in s.exec(budget.select(Clip)).all():
                c.created_at = now() - timedelta(days=30)
                s.add(c)
            s.commit()
    wipe()
    monkeypatch.setattr(budget, "queue_is_low", lambda: False)
    monkeypatch.setattr(pace, "forced", lambda at=None: None)
    monkeypatch.setattr(growth, "source_factor", lambda sid: {7: 1.5, 8: 0.6}.get(sid, 1.0))
    yield
    wipe()


def _mounted(*values):
    budget.record([(v, True) for v in values])


def _age(hours):
    """Vieillit tout l'historique."""
    with db.session() as s:
        row = s.get(Setting, budget.KEY)
        row.value = json.dumps([[t - hours * 3600, v, m] for t, v, m in json.loads(row.value)])
        s.add(row)
        s.commit()


def test_bar_keeps_the_planned_pace(clean, monkeypatch):
    monkeypatch.setattr(get_settings(), "render_per_day", 8)  # 2 toutes les 6 h
    assert budget.bar() == 0
    budget.record([(v, False) for v in (0.5, 0.9, 0.7, 0.6, 0.8)])
    assert budget.bar() == 0  # rien de monté : tout moment assez bien noté passe
    _mounted(0.85)
    assert budget.bar() == 0.425  # à moitié du rythme prévu : la moitié de la 2e valeur
    _mounted(0.75)
    assert budget.bar() == 0.85  # au rythme prévu : 2e valeur
    _mounted(0.75, 0.75)
    assert budget.bar() == 0.9  # deux fois trop : la meilleure seulement
    _age(7)
    assert budget.bar() == 0  # plus rien de monté depuis 6 h
    monkeypatch.setattr(get_settings(), "render_per_day", 0)
    assert budget.bar() == 0


def test_forced_pace_raises_the_limit(clean, monkeypatch):
    monkeypatch.setattr(get_settings(), "render_per_day", 1)
    monkeypatch.setattr(pace, "forced", lambda at=None: {"level": 1})
    monkeypatch.setattr(pace, "level", lambda: 1)
    assert budget.per_day() == 2


def test_yesterday_can_not_block_today(clean, monkeypatch):
    """22/12 : 80 moments très bien notés la veille, puis 1 h 50 presque sans montage : la barre était restée à 1,36."""
    monkeypatch.setattr(get_settings(), "render_per_day", 40)
    _mounted(*[1.4] * 100)
    _age(7)
    assert budget.bar() == 0
    _mounted(*[1.0] * 5)  # la moitié des 10 prévus en 6 h
    budget.record([(0.8, False)] * 10)
    assert budget.bar() == 0.7  # la barre d'hier (1,4) divisée par 2, pas inatteignable


def test_old_values_are_forgotten(clean, monkeypatch):
    budget.record([(0.9, True)])
    _age(60)
    budget.record([(0.3, False)])
    assert [v for _, v, _ in budget._history()] == [0.3]


def test_low_queue_opens_the_gate(clean, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(platforms, "enabled", lambda p: p == "youtube")
    assert budget.queue_is_low()
    with db.session() as s:
        for i in range(budget.LOW_QUEUE):
            s.add(Post(clip_id=i, platform="youtube"))
        s.commit()
    assert not budget.queue_is_low()


def _analyze(monkeypatch, notes, polish, source_id=None, **settings):
    """analyze() sur des moments notés `notes` à la 1re lecture ; polish(titre) → (note, titre, question) ou None."""
    s = get_settings()
    for k, v in {"polish": True, "polish_before_render": True, "polish_average": True, "publish_min_llm": 8,
                 "clip_min_llm": 6, "min_score": 0, "clips_per_video": 60, "clips_max_per_video": 2,
                 "llm_recut": False, "min_words_to_rate": 0, "render_per_day": 1, **settings}.items():
        monkeypatch.setattr(s, k, v)
    monkeypatch.setattr(media, "loudness_per_second", lambda w: np.zeros(600))
    monkeypatch.setattr(llm, "provider", lambda: "ollama")
    monkeypatch.setattr(llm, "api_ready", lambda *a: False)
    monkeypatch.setattr(llm, "last_judge", lambda: "ia|m")
    monkeypatch.setattr("app.pipeline.calibrate.calibrated", lambda *a: True)
    monkeypatch.setattr(sponsor, "excluded", lambda *a, **k: [])
    monkeypatch.setattr(sponsor, "on_screen", lambda *a: False)
    monkeypatch.setattr(process, "set_status", lambda *a, **k: None)
    monkeypatch.setattr(process, "Progress", lambda *a, **k: lambda pct: None)
    monkeypatch.setattr(highlights, "find_moments", lambda *a, **k: [
        highlights.Moment(start=i * 100, end=i * 100 + 60, score=0.5, features={}) for i in range(len(notes))])
    left, asked = list(notes), []
    names = ["vole un avion", "percute la police", "saute du pont", "braque la banque", "perd sa moto"]

    def rate(*a, **k):
        note = left.pop(0)
        return note and (note, f"Yann {names[len(notes) - len(left) - 1]} GTA 6", "accroche", "question ?", "")
    monkeypatch.setattr(llm, "rate", rate)
    monkeypatch.setattr(llm, "polish", lambda text, title, *a, **k: asked.append(title) or polish(title))
    segs = [{"start": i * 100 + 1.0, "end": i * 100 + 50.0, "text": f"alors là {names[i]} c'est fou regarde ça"}
            for i in range(len(notes))]
    video = SimpleNamespace(id=1, key="bud:x", title="live GTA 6", source_id=source_id, is_live=False,
                            created_at=now(), path="x.mp4")
    monkeypatch.setattr(process, "streamer_name", lambda v: "Yann")
    return process.analyze(video, None, segs, 600.0), asked


def test_moment_refused_by_the_second_reading_is_not_rendered(clean, monkeypatch):
    def polish(title):
        return (4.0, "", "") if "avion" in title else (9.0, "Yann rate son braquage de fou dans GTA 6", "")
    moments, asked = _analyze(monkeypatch, [9.5, 9.0], polish)
    assert len(asked) == 2 and len(moments) == 1
    m = moments[0]
    assert m.title == "Yann rate son braquage de fou dans GTA 6"  # titre revu avant d'être incrusté
    assert m.features["polished"] and m.features["polish_score"] == 9.0 and "hook" not in m.features
    assert curate.note_reason(m.features, 8) == ""
    assert len(budget._history()) == 1


def test_only_moments_above_the_bar_are_rendered(clean, monkeypatch):
    _mounted(0.99, 0.99)
    moments, asked = _analyze(monkeypatch, [8.5, 8.4], lambda t: (8.5, "", ""), source_id=8)
    assert moments == [] and asked == []  # streamer faible, trop loin de la barre : l'IA n'est même pas dérangée
    moments, asked = _analyze(monkeypatch, [9.5, 9.5], lambda t: (9.5, "", ""), source_id=7)
    assert len(moments) == 2


def test_silent_ai_does_not_stop_production(clean, monkeypatch):
    moments, asked = _analyze(monkeypatch, [9.5, 9.0], lambda t: None)
    assert len(moments) == 2 and len(asked) == 1  # une seule question ; le tri relira avant l'envoi
    assert not any(m.features.get("polished") for m in moments)


def test_unrated_moment_is_not_rendered(clean, monkeypatch):
    """22/12 : un moment sans note de l'IA valait 1 (le son et le chat seuls) et passait devant les mieux notés."""
    moments, asked = _analyze(monkeypatch, [None, 9.0], lambda t: (9.0, "", ""))
    assert [m.features["llm"] for m in moments] == [9.0]
    assert moments[0].features["rated_by"] == "ia|m"
    monkeypatch.setattr(budget, "queue_is_low", lambda: True)  # file presque vide : mieux que rien
    moments, asked = _analyze(monkeypatch, [None, 9.0], lambda t: (9.0, "", ""))
    assert len(moments) == 2


def test_slow_ai_does_not_rate_the_whole_list(clean, monkeypatch):
    """Les IA en ligne tombent en pause pendant l'analyse : l'IA du serveur ne finit pas toute la liste."""
    monkeypatch.setattr(process, "clip_count", lambda d: 1)
    online = [6, 6]  # IA rapide disponible pour les 2 premières notes, puis seulement 3 notes par clip voulu
    monkeypatch.setattr(process, "pool_factor", lambda s: online.pop() if online else 3)
    moments, asked = _analyze(monkeypatch, [7.0, 7.0, 7.5, 9.9, 9.9], lambda t: (9.0, "", ""))
    assert asked == ["Yann saute du pont GTA 6"]  # le meilleur des 3 premiers ; les 2 derniers n'ont pas été notés


def test_review_can_be_left_to_the_queue(clean, monkeypatch):
    moments, asked = _analyze(monkeypatch, [9.5], lambda t: (1.0, "", ""), polish_before_render=False)
    assert len(moments) == 1 and not asked


def test_repeated_429_waits_longer(monkeypatch):
    p = SimpleNamespace(name="t429", label="T", url="http://x", key="k", model="m", fallback="", extra={})
    waits = []
    monkeypatch.setattr(cloud, "_pause", lambda p, s, why: waits.append(s))
    monkeypatch.setattr(cloud, "_model", lambda p, t: "m")
    req = httpx.Request("POST", "http://x")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(429, headers={"retry-after": "5"}, request=req))
    for _ in range(10):
        with pytest.raises(httpx.HTTPStatusError):
            cloud._ask_one(p, "q", 5, 10, False, 0.5)
    assert waits[:4] == [5, 30, 60, 120] and waits[-1] == 3600
    ok = {"choices": [{"message": {"content": "oui"}}]}
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(200, json=ok, request=req))
    assert cloud._ask_one(p, "q", 5, 10, False, 0.5) == "oui"
    assert cloud._state("t429").refused == 0
