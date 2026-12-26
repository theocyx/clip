"""Mode buzz : quelques jours à fond (plus de Shorts, note minimale abaissée), puis retour au normal tout seul."""
from datetime import timedelta

from app import boost, curate, learning, pace, platforms, worker
from app.models import now
from app.pipeline import process
from tests.files import clip_file


def _reset(monkeypatch):
    for k in (boost.KEY, boost.AUTO_KEY, pace.FORCE_KEY):
        platforms._put(k, None)
    monkeypatch.setattr(boost.notify, "send", lambda text: True)
    monkeypatch.setattr(pace.notify, "send", lambda text: True)


def test_boost_lowers_floor_and_forces_pace(monkeypatch):
    _reset(monkeypatch)
    cfg = boost.get_settings()
    monkeypatch.setattr(cfg, "publish_min_llm", 8)
    monkeypatch.setattr(cfg, "clip_min_llm", 6)
    monkeypatch.setattr(cfg, "publish_top_pct", 20)
    monkeypatch.setattr(learning, "current", lambda: {"min_llm": 8.5})
    monkeypatch.setattr(worker.gta6, "active", lambda: False)
    monkeypatch.setattr(platforms, "daily_limit", lambda p: 16)
    assert curate.min_llm() == 8.5 and curate.base_min() == 8
    assert process.render_floor({"min_llm": 8.5}) == 7.5
    boost.start(days=2, level=20, floor=7)
    assert boost.active()["level"] == 20
    assert curate.min_llm() == 7 and curate.base_min() == 7  # seuil appris ignoré
    assert curate.score_bar() is None  # pas de seuil « top % »
    assert process.render_floor({"min_llm": 8.5}) == 6  # montés dès 6
    assert worker.post_limit("youtube") == 20  # prime sur la limite de l'interface
    assert boost.status()["on"]
    boost.stop()
    assert boost.active() is None and pace.forced() is None
    assert curate.min_llm() == 8.5


def test_auto_start_once_and_end(monkeypatch):
    _reset(monkeypatch)
    cfg = boost.get_settings()
    end = (now() + timedelta(days=2)).replace(tzinfo=None)
    local = end.replace(tzinfo=boost.ZoneInfo("UTC")).astimezone(boost.ZoneInfo(cfg.timezone))
    monkeypatch.setattr(cfg, "boost_auto_until", local.strftime("%Y-%m-%d %H:%M"))
    assert boost.check() is not None  # lancé tout seul
    assert abs((boost.active()["until"] - end).total_seconds()) < 120
    boost.stop()
    assert boost.check() is None  # arrêté à la main : pas relancé
    monkeypatch.setattr(cfg, "boost_auto_until", "2020-01-01 00:00")
    assert boost.check() is None  # date passée : rien
    boost.start(until=now() - timedelta(minutes=1))
    assert boost.active() is None
    boost.check()
    assert platforms._get(boost.KEY) is None  # mode terminé rangé
    _reset(monkeypatch)


def test_polish_fails_once_then_goes_in_boost(monkeypatch):
    """Mode buzz : l'IA trop lente ne bloque plus un clip trois tours de tri, et une note 7,3 passe."""
    import json

    from app import db
    from app.models import Clip, ClipInfo, Post, Video
    from app.pipeline import llm

    _reset(monkeypatch)
    cfg = boost.get_settings()
    for k, v in {"publish_min_llm": 8, "polish": True, "polish_per_run": 4}.items():
        monkeypatch.setattr(cfg, k, v)
    monkeypatch.setattr(llm, "polish", lambda *a, **k: None)  # l'IA ne répond pas
    boost.start(days=1, floor=7)
    with db.session() as s:
        v = Video(key="boost:1", url="u", title="GTA 6 RP", status="done")
        s.add(v)
        s.commit()
        c = Clip(video_id=v.id, group="b1", start=0, end=30, score=0.9, title="GTA 6 : la fuite", path=clip_file(),
                 status="ready")
        s.add(c)
        s.commit()
        s.add(ClipInfo(clip_id=c.id, data=json.dumps({"llm": 7.3, "text": "il s'enfuit en hélico"})))
        s.add(Post(clip_id=c.id, platform="youtube"))
        s.commit()
        clip_id = c.id
    curate.run()
    with db.session() as s:
        post = s.exec(worker.select(Post).where(Post.clip_id == clip_id)).first()
        clip = s.get(Clip, clip_id)
        info = json.loads(s.get(ClipInfo, clip_id).data)
        assert post.status == "pending" and info["polished"]
        assert curate.publish_block(post, clip, s.get(Video, clip.video_id), info) == ""
        assert worker.next_post(s, "youtube").id == post.id
        s.delete(post)
        s.commit()
    boost.stop()
