"""Seuil de note vérifié au moment de l'envoi, et consigne de l'IA sans note d'exemple à recopier."""
import json
import re

from sqlmodel import delete

from app import curate, db, worker
from app.config import get_settings
from app.models import Clip, ClipInfo, Post, PostStat, Source, Video
from app.pipeline import llm
from tests.files import clip_file


def _cleanup():
    with db.session() as s:
        for m in (PostStat, Post, ClipInfo, Clip):
            s.exec(delete(m))
        s.commit()


def test_prompts_have_no_example_score():
    # 02/12 : 38 clips sur 71 notés exactement 6,4, le 1er exemple « (ex. 6.4, 7.2…) » de la consigne
    for prompt in (llm.PROMPT, llm.POLISH):
        assert not re.search(r"\d[.,]\d", prompt)


def test_publish_waits_for_minimum_and_review(monkeypatch):
    _cleanup()
    cfg = get_settings()
    for k, v in {"publish_min_llm": 8, "polish": True, "diverse_last": 0}.items():
        monkeypatch.setattr(cfg, k, v)
    monkeypatch.setattr(worker.gta6, "active", lambda: False)
    monkeypatch.setattr(worker.growth, "queue_boosts", lambda: {})
    plat = "gate_test"  # plateforme à part : la file des autres tests n'interfère pas
    with db.session() as s:
        src = Source(name="Gate", platform="twitch", url="https://twitch.tv/gate")
        s.add(src)
        s.commit()
        v = Video(key="gate:1", url="u", title="GTA 6 RP", source_id=src.id, status="done")
        s.add(v)
        s.commit()

        def clip(score, info, error=""):
            c = Clip(video_id=v.id, group=f"g{score}", start=0, end=30, score=score, title=f"GTA 6 {score}",
                     path=clip_file(), status="ready")
            s.add(c)
            s.commit()
            s.add(ClipInfo(clip_id=c.id, data=json.dumps(info)))
            p = Post(clip_id=c.id, platform=plat, error=error)
            s.add(p)
            s.commit()
            return c.id, p.id

        clip(0.9, {"llm": 7.5})  # monté entre deux tris : la note n'a jamais été vérifiée
        good, good_post = clip(0.8, {"llm": 8.5})
        assert worker.next_post(s, plat) is None  # 7,5 refusé, 8,5 attend la 2e relecture

        s.merge(ClipInfo(clip_id=good, data=json.dumps({"llm": 8.5, "polished": True, "polish_score": 8.3})))
        s.commit()
        assert worker.next_post(s, plat).id == good_post

        s.merge(ClipInfo(clip_id=good, data=json.dumps({"llm": 8.5, "polished": True, "polish_score": 7.2})))
        s.commit()
        assert worker.next_post(s, plat) is None  # recalé : moyenne des 2 lectures 7,85 < 8

        _, forced = clip(0.1, {"llm": 6}, error=curate.FORCED)
        assert worker.next_post(s, plat).id == forced  # relancé à la main : part quand même
    _cleanup()


def test_review_retried_then_first_note_kept(monkeypatch):
    _cleanup()
    cfg = get_settings()
    for k, v in {"publish_min_llm": 8, "polish": True, "polish_per_run": 4}.items():
        monkeypatch.setattr(cfg, k, v)
    monkeypatch.setattr(llm, "polish", lambda *a, **k: None)  # l'IA ne rend rien de lisible
    with db.session() as s:
        v = Video(key="gate:2", url="u", title="GTA 6 RP", status="done")
        s.add(v)
        s.commit()
        c = Clip(video_id=v.id, group="g2", start=0, end=30, score=0.9, title="GTA 6 : la fuite", path=clip_file(),
                 status="ready")
        s.add(c)
        s.commit()
        s.add(ClipInfo(clip_id=c.id, data=json.dumps({"llm": 8.6, "text": "il s'enfuit en hélico"})))
        s.add(Post(clip_id=c.id, platform="youtube"))
        s.commit()
        clip_id = c.id

    def state():
        with db.session() as s:
            post = s.exec(worker.select(Post).where(Post.clip_id == clip_id)).first()
            clip = s.get(Clip, clip_id)
            video = s.get(Video, clip.video_id)
            info = json.loads(s.get(ClipInfo, clip_id).data)
            return info, curate.publish_block(post, clip, video, info)

    for tries in (1, 2):
        curate.run()
        info, why = state()
        assert info["polish_tries"] == tries and "relecture" in why
    curate.run()
    info, why = state()
    assert info["polished"] and why == ""  # 3 échecs : part sur sa 1re note (8,6 ≥ 8)
    _cleanup()
