"""Apprentissage flops vs succès (05/12) : vues réelles d'abord, rétention ignorée sous quelques vues, vieux Shorts
écartés, faits mesurés donnés à l'IA, streamers qui font des vues mis en avant dans la file."""
import json
from datetime import timedelta

from sqlmodel import delete, select

from app import db, growth, learning, platforms, worker
from app.config import get_settings
from app.models import Clip, ClipInfo, Post, PostStat, Setting, Source, Tuning, Video, now
from app.pipeline import llm


def _cleanup():
    with db.session() as s:
        for m in (PostStat, Post, ClipInfo, Clip, Tuning):
            s.exec(delete(m))
        for v in s.exec(select(Video)).all():
            s.delete(v)
        row = s.get(Setting, growth.SOURCES_KEY)
        if row:
            s.delete(row)
        s.commit()


def seed(specs, days_ago=5):
    """specs : [(streamer, durée, vues, rétention, layout)] → Shorts YouTube publiés il y a `days_ago` jours."""
    t0 = now() - timedelta(days=days_ago)
    ids = {}
    with db.session() as s:
        for name in {sp[0] for sp in specs}:
            src = s.exec(select(Source).where(Source.name == name)).first()
            if not src:
                src = Source(name=name, platform="twitch", url=f"https://x/{name}")
                s.add(src)
                s.commit()
            ids[name] = src.id
        for i, (name, dur, views, ret, layout) in enumerate(specs):
            v = Video(key=f"flops:{days_ago}:{i}", url="u", title="GTA 6", status="done", source_id=ids[name])
            s.add(v)
            s.commit()
            c = Clip(video_id=v.id, group=f"f{days_ago}-{i}", start=0, end=dur, title=f"{name} GTA 6 clip {i}", path="")
            s.add(c)
            s.commit()
            learning.save_clip_info(c.id, {"llm": 8 if views > 300 else 5, "heur": 0.5, "hook": "h", "text": "t",
                                           "layout": layout})
            p = Post(clip_id=c.id, platform="youtube", status="published", remote_id=f"fl{days_ago}-{i}",
                     published_at=t0 + timedelta(hours=i))
            s.add(p)
            s.commit()
            s.add(PostStat(post_id=p.id, fetched_at=p.published_at + timedelta(hours=72), views=views,
                           likes=views // 20, avg_view_pct=ret))
        s.commit()
    return ids


SPECS = ([("Michou", 40, 1000 + 100 * i, 45, "split") for i in range(5)]
         + [("Scok", 70, 120 + 5 * i, 25, "classic") for i in range(5)]
         + [("Gotaga", 40, 500 + 10 * i, 35, "split") for i in range(4)]
         + [("Snakou", 40, 1, 95, "classic")])


def test_retention_ignored_under_few_views():
    _cleanup()
    seed(SPECS)
    perf = learning.performances()
    views = learning.views_at_age()
    tiny = next(cid for cid, v in views.items() if v == 1)
    best = max(views, key=views.get)
    # le Short à 1 vue regardé à 95 % n'est plus classé parmi les meilleurs
    assert perf[tiny] < 0.2 and perf[best] > 0.9


def test_old_shorts_ignored(monkeypatch):
    _cleanup()
    seed(SPECS)
    seed([("Old", 40, 99999, 99, "split")] * 3, days_ago=400)
    assert max(learning.views_at_age().values()) < 99999
    monkeypatch.setattr(get_settings(), "learn_since", "")
    assert max(learning.views_at_age().values()) == 99999


def test_learn_uses_real_hits_and_facts(monkeypatch):
    _cleanup()
    seed(SPECS)
    seen = {}

    def fake(top, flop, facts=None):
        seen.update(top=top, flop=flop, facts=facts)
        return ["Les clips de 15-20 s marchent le mieux", "Miser sur Michou"]

    monkeypatch.setattr(llm, "analyze", fake)
    assert learning.learn(force=True)["learned"]
    t = learning.current()
    assert all(c["views"] >= 1000 for c in t["top"])  # vrais succès en exemple
    assert seen["flop"][0]["views"] == 1
    facts = " ".join(t["playbook"])
    assert "Michou" in facts and "Scok" in facts and "30-45 s" in facts
    assert t["rules"] == ["Miser sur Michou"]  # la durée inventée est écartée
    assert t["goal"]["goal"] == get_settings().view_goal and t["goal"]["best"] == 1400
    g = learning.guidance(t)
    assert "Objectif de la chaîne" in g and "Faits mesurés" in g and "1400 vues" in g


def test_checked_rules():
    facts = ["Durée : 30-45 s → 600 vues en médiane (5 Shorts), à privilégier ; 60 s et plus → 120 (5), à éviter."]
    assert learning.checked_rules(["Viser 30-45 s", "Faire 15 s", "Titre court"], facts) == \
        ["Viser 30-45 s", "Titre court"]


def test_source_factor_ranks_queue(monkeypatch):
    _cleanup()
    ids = seed(SPECS)
    platforms._put(growth.SOURCES_KEY, json.dumps(growth.compute_source_scores(), ensure_ascii=False))
    assert growth.source_factor(ids["Michou"]) > 1.2
    assert growth.source_factor(ids["Scok"]) < 0.8
    assert growth.source_factor(None) == 1.0
    with db.session() as s:
        vm = s.exec(select(Video).where(Video.source_id == ids["Michou"])).first()
        vs = s.exec(select(Video).where(Video.source_id == ids["Scok"])).first()
    c = Clip(video_id=0, group="x", start=0, end=30, score=0.7)
    assert worker.rank(c, vm) > worker.rank(c, vs)
    monkeypatch.setattr(get_settings(), "source_priority", False)
    assert growth.source_factor(ids["Michou"]) == 1.0
