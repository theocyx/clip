"""Deux versions par moment (18/12) : YouTube court (30-45 s, vues ×3-5) et TikTok > 1 min (Creator Rewards)."""
import json

from sqlmodel import select

from app import curate, db
from app.config import get_settings
from app.models import Clip, ClipInfo, Post, Video
from app.pipeline import highlights, process
from app.pipeline.highlights import Moment


def segs(n=40, step=2.0):
    return [{"start": i * step, "end": i * step + 1.8, "text": f"phrase {i}"} for i in range(n)]


def test_short_window_keeps_punchline_and_sentence_start():
    a, b = highlights.short_window(segs(), 4.0, 70.0, None, 30, 40, 45)
    assert b == 70.0 and 30 <= b - a <= 45
    assert any(abs(a - (sg["start"] - 0.3)) < 1e-6 for sg in segs())  # commence sur un début de phrase


def test_short_window_follows_early_peak():
    a, b = highlights.short_window(segs(), 4.0, 70.0, 20.0, 30, 40, 45)
    assert a <= 20.0 <= b and 30 <= b - a <= 45 and b < 70.0


def test_short_moment_single_version():
    assert highlights.short_window(segs(), 0.0, 40.0, None, 30, 40, 45) == (0.0, 40.0)


def test_jobs_make_youtube_variant(monkeypatch):
    s = get_settings()
    for k, v in {"platform_cuts": True, "publish_youtube": True, "publish_tiktok": True}.items():
        monkeypatch.setattr(s, k, v)
    m = Moment(start=4.0, end=70.0, score=0.9)
    m.features = {"peak": None, "text": "x", "group": "g1"}
    out = process.jobs([m], segs())
    assert [v for _, v in out] == ["", "youtube"]
    main, short = out[0][0], out[1][0]
    assert main.features["platform"] == "tiktok" and short.features["platform"] == "youtube"
    assert short.features["group"] == "g1" and short.end - short.start <= 45 and main.end == 70.0
    monkeypatch.setattr(s, "platform_cuts", False)
    assert [v for _, v in process.jobs([m], segs())] == [""]


def test_posts_only_for_own_platform(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "publish_youtube", True)
    monkeypatch.setattr(s, "publish_tiktok", True)
    with db.session() as ss:
        v = Video(key="cuts:v", url="u", status="done")
        ss.add(v)
        ss.commit()
        ss.refresh(v)
        ids = []
        for plat in ("youtube", "tiktok", ""):
            c = Clip(video_id=v.id, group="cuts", start=0, end=40, title="T")
            ss.add(c)
            ss.commit()
            ss.refresh(c)
            ss.add(ClipInfo(clip_id=c.id, data=json.dumps({"platform": plat} if plat else {})))
            ss.commit()
            process.queue_posts(ss, c)
            ids.append(c.id)
        got = [sorted(p.platform for p in ss.exec(select(Post).where(Post.clip_id == i)).all()) for i in ids]
        assert got == [["youtube"], ["tiktok"], ["tiktok", "youtube"]]
        sib = curate.sibling_polish(ss, ss.get(Clip, ids[0]), {"platform": "youtube"})
        assert sib is None  # aucune version relue
        ss.merge(ClipInfo(clip_id=ids[1], data=json.dumps({"platform": "tiktok", "polished": True,
                                                            "polish_score": 8.4, "polish_cal": True})))
        ss.commit()
        sib = curate.sibling_polish(ss, ss.get(Clip, ids[0]), {"platform": "youtube", "llm": 8})
        assert sib["polish_score"] == 8.4 and sib["polished"] and sib["platform"] == "youtube"
        for i in ids:
            for p in ss.exec(select(Post).where(Post.clip_id == i)).all():
                ss.delete(p)
            ss.delete(ss.get(ClipInfo, i))
            ss.delete(ss.get(Clip, i))
        ss.delete(ss.get(Video, v.id))
        ss.commit()
