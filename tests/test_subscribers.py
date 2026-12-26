"""Conversion vues → abonnés : série « épisode X » par streamer, raison de s'abonner dans le 1er commentaire,
appel à l'écran jugé sur les abonnés gagnés pour 1000 vues."""
import json
from datetime import timedelta

from sqlmodel import delete, select

from app import db, experiments, interact, learning, worker
from app.config import get_settings
from app.models import Clip, ClipInfo, Post, PostStat, Source, Video, now
from app.pipeline import process
from tests.files import clip_file


def _cleanup():
    with db.session() as s:
        for m in (PostStat, Post, ClipInfo, Clip, Video, Source):
            s.exec(delete(m))
        s.commit()


def _source(s, name):
    src = Source(name=name, platform="twitch", url=f"https://twitch.tv/{name.lower()}")
    s.add(src)
    s.commit()
    v = Video(key=f"sub:{name}", url="https://twitch.tv/videos/1", title="GTA 6 RP", status="done",
              source_id=src.id)
    s.add(v)
    s.commit()
    return v


def _clip(s, video, title, published_h=None, info=None):
    c = Clip(video_id=video.id, group=f"g{title}", start=0, end=30, score=0.5, title=title, path=clip_file())
    s.add(c)
    s.commit()
    s.add(ClipInfo(clip_id=c.id, data=json.dumps(info or {})))
    p = Post(clip_id=c.id, platform="youtube")
    if published_h is not None:
        p.status, p.remote_id, p.published_at = "published", f"yt{c.id}", now() - timedelta(hours=published_h)
    s.add(p)
    s.commit()
    return c, p


def test_episode_numbers_per_streamer():
    _cleanup()
    with db.session() as s:
        sq, ot = _source(s, "Squeezie"), _source(s, "Domingo")
        a, _ = _clip(s, sq, "A", published_h=30)
        b, _ = _clip(s, sq, "B", published_h=5)
        _clip(s, ot, "Autre", published_h=10)  # autre streamer : autre série
        nxt, _ = _clip(s, sq, "C")  # pas encore publié : épisode suivant
        news, _ = _clip(s, sq, "Actu", info={"kind": "news"})
    assert interact.episode(a.id) == ("Squeezie GTA 6", 1)
    assert interact.episode(b.id) == ("Squeezie GTA 6", 2)
    assert interact.episode(nxt.id) == ("Squeezie GTA 6", 3)
    assert interact.episode(news.id) == ("", 0)
    assert interact.series_line(nxt.id) == "📺 Série « Squeezie GTA 6 » · épisode 3"
    with db.session() as s:
        c, v = s.get(Clip, nxt.id), s.get(Video, nxt.video_id)
    assert "📺 Série « Squeezie GTA 6 » · épisode 3" in worker.description(c, v)[0]
    _cleanup()


def test_series_can_be_turned_off(monkeypatch):
    _cleanup()
    with db.session() as s:
        a, _ = _clip(s, _source(s, "Squeezie"), "A", published_h=3)
    monkeypatch.setattr(get_settings(), "series", False)
    assert interact.series_line(a.id) == ""
    assert interact.sub_comment_line({}, a.id) == interact.SUB_COMMENT["clip"]
    _cleanup()


def test_first_comment_gives_a_reason_to_subscribe():
    _cleanup()
    with db.session() as s:
        sq = _source(s, "Squeezie")
        _clip(s, sq, "A", published_h=30)
        b, _ = _clip(s, sq, "B", published_h=2)
    text = interact.comment_text({"question": "Il aurait dû fuir ?"}, "B", b.id)
    first, sub = text.split("\n\n")
    assert first == "Il aurait dû fuir ? 👇"  # la question reste visible sans déplier
    assert sub == "🔔 Épisode 2 de la série Squeezie GTA 6 : abonne-toi pour ne pas rater le 3"
    assert interact.comment_text({"kind": "news"}, "Grève").endswith(interact.SUB_COMMENT["news"])
    assert interact.comment_text({"kind": "news", "story": True}, "x").endswith(interact.SUB_COMMENT["story"])
    _cleanup()


def test_sub_conversion_ranks_subscribers_per_1000_views():
    _cleanup()
    ids = []
    with db.session() as s:
        v = _source(s, "Squeezie")
        for i, (views, subs) in enumerate(((1000, 0), (1000, 0), (500, 2), (2000, 1), (50, 5), (1000, None))):
            c, p = _clip(s, v, f"S{i}", published_h=100 + i)
            s.add(PostStat(post_id=p.id, views=views, likes=0, comments=0, shares=0, subs=subs))
            ids.append(c.id)
        s.commit()
    conv = learning.sub_conversion()
    assert ids[4] not in conv and ids[5] not in conv  # trop peu de vues / abonnés pas relevés
    assert conv[ids[0]] == conv[ids[1]] < conv[ids[3]] < conv[ids[2]]  # 0 = ex æquo ; 4 ‰ > 0,5 ‰
    _cleanup()


def test_sub_conversion_empty_without_any_subscriber():
    _cleanup()
    with db.session() as s:
        v = _source(s, "Squeezie")
        for i in range(4):
            _, p = _clip(s, v, f"Z{i}", published_h=50)
            s.add(PostStat(post_id=p.id, views=1000, likes=0, comments=0, shares=0, subs=0))
        s.commit()
    assert learning.sub_conversion() == {}  # rien à départager : l'appel à l'écran reste sur sa version par défaut
    _cleanup()


def test_cta_on_by_default_and_judged_on_subscribers():
    spec = experiments.factors("clip")["cta"]
    assert spec["default"] == "suite" and spec["metric"] == "subs" and "suite" in spec["variants"]
    assert all(v == "off" or v in process.CTA_TEXTS for v in spec["variants"])
    for txt in process.CTA_TEXTS.values():
        assert len(txt) <= 40  # 2 lignes de 20 caractères dans la pastille
