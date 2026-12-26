"""Les meilleurs clips partent en premier : fraîcheur = simple bonus, notes IA fines, réserve par plateforme."""
import json
from datetime import timedelta

from tests.test_growth import _cleanup, _video

from app import curate, db, gta6, worker
from app.config import get_settings
from app.models import Clip, ClipInfo, Post, Tuning
from app.pipeline import llm
from tests.files import clip_file


def test_note10_reads_decimals():
    assert llm.note10(7) == 7.0
    assert llm.note10("7,4") == 7.4
    assert llm.note10("7.46/10") == 7.5
    assert llm.note10(74) == 7.4  # répondu sur 100
    assert llm.note10(-3) == 0.0 and llm.note10(12) == 1.2
    res = llm.parse('{"pub": false, "score": "7.8", "title": "t", "hook": "h"}')
    assert res[0] == 7.8
    assert llm.parse('{"pub": true, "score": 9}')[0] == 0.0  # pub : toujours 0
    assert "décimale" in llm.PROMPT and "décimale" in llm.POLISH


def test_best_clip_first_even_in_gta6_mode(monkeypatch):
    """Cas réel du 29/11 : Gotaga 0,80 vieux de 24 h restait derrière un clip à 0,68 de 36 min (et à 0,53
    publié 1 min après sa création) parce que le score était divisé par 2 toutes les 3 h."""
    _cleanup()
    monkeypatch.setattr(gta6, "active", lambda at=None: True)
    monkeypatch.setattr(worker.growth, "queue_boosts", lambda: {})
    cfg = get_settings()
    monkeypatch.setattr(cfg, "gta6_fresh_bonus", 0.15)
    monkeypatch.setattr(cfg, "gta6_fresh_hours", 3)
    with db.session() as s:
        v = _video(s, "rank:gta", title="GTA 6 day one")
        ids = {}
        for name, score, age in (("gotaga", 0.8044, 24.4), ("frais", 0.6798, 0.6), ("tout_neuf", 0.5309, 0.0),
                                 ("proche", 0.79, 0.2)):
            c = Clip(video_id=v.id, group=name, start=0, end=30, score=score, title=name, path=clip_file(),
                     created_at=worker.now() - timedelta(hours=age))
            s.add(c)
            s.commit()
            p = Post(clip_id=c.id, platform="youtube")
            s.add(p)
            s.commit()
            ids[p.id] = name
        order = [ids[p.id] for p, _ in worker.queue(s, "youtube")]
    # « proche » (0,79, tout frais) passe d'un poil devant 0,80 vieux d'un jour ; les clips moyens restent derrière
    assert order == ["proche", "gotaga", "frais", "tout_neuf"]
    _cleanup()


def test_reserve_counted_per_platform(monkeypatch):
    """TikTok (en pause) ne prend plus les places de la réserve YouTube."""
    _cleanup()
    cfg = get_settings()
    for k, v in {"reserve": True, "publish_min_llm": 7, "reserve_max": 2, "publish_top_pct": 0}.items():
        monkeypatch.setattr(cfg, k, v)
    with db.session() as s:
        s.add(Tuning(samples=40, data=json.dumps({"min_llm": 8})))  # tout ce qui est à 7 part en réserve
        s.commit()
        v = _video(s, "reserve:plat")
        posts = {}
        for name, score in (("a", 0.9), ("b", 0.8), ("c", 0.7)):
            c = Clip(video_id=v.id, group=name, start=0, end=40, score=score, title=f"Domingo GTA 6 : {name}",
                     path=clip_file())
            s.add(c)
            s.commit()
            s.add(ClipInfo(clip_id=c.id, data=json.dumps({"llm": 7.4, "text": "gta 6 braquage"})))
            for platform in ("youtube", "tiktok"):
                p = Post(clip_id=c.id, platform=platform)
                s.add(p)
                s.commit()
                posts[(name, platform)] = p.id
    out = curate.run()
    with db.session() as s:
        st = {k: s.get(Post, pid) for k, pid in posts.items()}
        for platform in ("youtube", "tiktok"):  # 2 places chacune : les 2 meilleurs gardés sur chaque plateforme
            assert curate.is_reserve(st[("a", platform)]) and curate.is_reserve(st[("b", platform)])
            assert st[("c", platform)].status == "cancelled" and "réserve pleine" in st[("c", platform)].error
        assert "7.4/10" in st[("a", "youtube")].error  # la note garde sa décimale
    assert out["reserve"] == 2
    _cleanup()
