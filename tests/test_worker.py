from app import db, platforms, worker
from app.config import get_settings
from app.models import Clip, Post, Video
from tests.files import clip_file


def test_publication_order_and_limits(monkeypatch):
    with db.session() as s:
        v = Video(key="w:1", url="u", title="t", status="done")
        s.add(v)
        s.commit()
        c1 = Clip(video_id=v.id, group="g", part=1, part_count=2, start=0, end=60, score=0.5, title="p1", path=clip_file())
        c2 = Clip(video_id=v.id, group="g", part=2, part_count=2, start=60, end=120, score=0.5, title="p2", path=clip_file())
        c3 = Clip(video_id=v.id, group="h", part=1, part_count=1, start=200, end=260, score=0.9, title="solo", path=clip_file())
        s.add_all([c1, c2, c3])
        s.commit()
        for c in (c1, c2, c3):
            s.add(Post(clip_id=c.id, platform="tiktok"))
        s.commit()

    sent = []
    platforms.set_enabled("tiktok", True)
    monkeypatch.setattr(worker, "connected", lambda p: True)
    monkeypatch.setitem(worker.PUBLISHERS, "tiktok", lambda clip, d, t, **_: sent.append(clip.title) or "id")
    monkeypatch.setattr(worker.get_settings(), "min_minutes_between_posts", 0)
    monkeypatch.setattr(worker.get_settings(), "publish_hours", "")
    monkeypatch.setattr(worker.get_settings(), "allow_parts", True)  # sinon les parties ne partent jamais (tri à l'envoi)

    for _ in range(4):
        worker.publish_once("tiktok")
    # le meilleur score d'abord, puis partie 1 avant partie 2
    assert sent == ["solo", "p1", "p2"]

    monkeypatch.setattr(worker.get_settings(), "min_minutes_between_posts", 90)
    with db.session() as s:
        assert not worker.can_post(s, "tiktok")


def test_ignored_video_stops_download(monkeypatch, tmp_path):
    import sys
    from app.pipeline import process, sources

    with db.session() as s:
        v = Video(key="w:cancel", url="u", title="longue", status="new")
        s.add(v)
        s.commit()
        vid = v.id

    # faux yt-dlp qui ne finit jamais
    monkeypatch.setattr(sources, "download_cmd", lambda url, out, live: [sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 2

    import pytest
    with pytest.raises(sources.Cancelled):
        sources.download("u", tmp_path, stop)

    # le traitement s'arrête aussi si la vidéo est ignorée entre deux étapes
    with db.session() as s:
        v = s.get(Video, vid)
        v.status = "skipped"
        s.add(v)
        s.commit()
    with pytest.raises(sources.Cancelled):
        process.stop_if_skipped(vid)
    assert worker.is_skipped(vid)


def test_check_source_keyword_filter(monkeypatch):
    from sqlmodel import select

    from app import db, platforms, worker
    from app.models import Source, Video
    from app.pipeline import sources

    with db.session() as s:
        src = Source(name="t", platform="twitch", url="https://www.twitch.tv/t", keywords="GTA", initialized=True)
        s.add(src)
        s.commit()
        s.refresh(src)
    monkeypatch.setattr(sources, "discover", lambda *a, **k: [
        sources.Found("twitch:kw1", "u1", "GTA 6 jour 1"), sources.Found("twitch:kw2", "u2", "Minecraft")])
    assert worker.check_source(src) == 1
    with db.session() as s:
        st = {v.key: v.status for v in s.exec(select(Video).where(Video.source_id == src.id))}
    assert st == {"twitch:kw1": "new", "twitch:kw2": "skipped"}


def test_next_video_newest_first_and_stale_chunks(monkeypatch):
    from datetime import timedelta as _td

    from app import worker as w
    from app.models import Video as V

    monkeypatch.setattr(w.gta6, "active", lambda: False)
    monkeypatch.setattr(w.get_settings(), "stale_chunk_hours", 6)
    with w.db.session() as s:
        for v in s.exec(w.select(V).where(w.col(V.status).in_(["new", "downloaded"]))).all():
            v.status = "done"
            s.add(v)
        old = V(key="stale:old", url="u", title="vieux", is_live=True, status="downloaded",
                created_at=w.now() - _td(hours=7))
        mid = V(key="stale:mid", url="u", title="moyen", is_live=True, status="downloaded",
                created_at=w.now() - _td(hours=2))
        new = V(key="stale:new", url="u", title="récent", is_live=True, status="downloaded",
                created_at=w.now() - _td(minutes=5))
        vod = V(key="stale:vod", url="u", title="vod", is_live=False, status="new")
        s.add_all([old, mid, new, vod])
        s.commit()
        ids = old.id, new.id, vod.id
    assert w.next_video().id == ids[1]
    with w.db.session() as s:
        o = s.get(V, ids[0])
        assert o.status == "skipped" and "6 h" in o.error
    assert w.next_download().id == ids[2]
    monkeypatch.setattr(w.get_settings(), "stale_chunk_hours", 0)
    assert w.drop_stale() == 0
    with w.db.session() as s:
        for k in ("stale:mid", "stale:new", "stale:vod"):
            v = s.exec(w.select(V).where(V.key == k)).first()
            v.status = "done"
            s.add(v)
        s.commit()


def test_tiktok_has_its_own_daily_cap(monkeypatch):
    """18/12 : le rythme auto YouTube (10/jour) bridait aussi TikTok ; TikTok va jusqu'à TIKTOK_DAILY_MAX (Zernio 15)."""
    from app import platforms
    s = get_settings()
    monkeypatch.setattr(s, "tiktok_daily_max", 15)
    monkeypatch.setattr(worker.pace, "forced", lambda: False)
    monkeypatch.setattr(worker.gta6, "active", lambda: False)
    monkeypatch.setattr(worker, "daily_cap", lambda: 10)
    monkeypatch.setattr(platforms, "daily_limit", lambda p: 100)
    assert worker.post_limit("tiktok") == 15 and worker.post_limit("youtube") == 10
    monkeypatch.setattr(platforms, "daily_limit", lambda p: 8)  # limite de l'interface plus basse : elle prime
    assert worker.post_limit("tiktok") == 8
    monkeypatch.setattr(s, "tiktok_daily_max", 0)  # 0 = comme avant (rythme auto)
    assert worker.post_limit("tiktok") == 8 and worker.post_limit("youtube") == 8


def test_httpx_urls_not_logged(tmp_path, monkeypatch):
    import logging
    from app import logs
    monkeypatch.setattr(get_settings(), "data_dir", tmp_path)
    logs.setup("test-secrets")
    assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING
    root = logging.getLogger()
    for h in [h for h in root.handlers if getattr(h, "baseFilename", "").endswith("test-secrets.log")]:
        root.removeHandler(h)
        h.close()


def test_stale_chunks_wait_longer_for_good_streamers(monkeypatch):
    from datetime import timedelta
    from app.models import now
    monkeypatch.setattr(get_settings(), "stale_chunk_hours", 6)
    monkeypatch.setattr(worker.growth, "source_factor", lambda sid: {1: 1.6, 2: 0.6}.get(sid, 1.0))
    with db.session() as s:
        good = Video(key="stale:good", url="u", status="downloaded", is_live=True, source_id=1,
                     created_at=now() - timedelta(hours=8))
        bad = Video(key="stale:bad", url="u", status="downloaded", is_live=True, source_id=2,
                    created_at=now() - timedelta(hours=4))
        s.add(good)
        s.add(bad)
        s.commit()
        ids = good.id, bad.id
    try:
        assert worker.drop_stale() == 1
        with db.session() as s:
            assert s.get(Video, ids[0]).status == "downloaded"  # Michou : 9,6 h de délai
            assert s.get(Video, ids[1]).status == "skipped"  # 3,6 h pour un streamer qui ne fait pas de vues
    finally:
        with db.session() as s:
            for i in ids:
                s.delete(s.get(Video, i))
            s.commit()
