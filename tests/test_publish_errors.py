"""Envois : une panne réseau, un plafond ou un redémarrage ne doit ni perdre un clip ni le publier deux fois."""
from datetime import timedelta

import httpx
import pytest

from app import curate, db, platforms, worker
from app.config import get_settings
from app.models import Clip, Post, Video
from app.publish import errors, tiktok, youtube
from tests.files import clip_file


@pytest.fixture
def pub(monkeypatch):
    """Deux clips en file sur chaque plateforme, publication permise tout de suite."""
    with db.session() as s:
        for p in s.exec(worker.select(Post)).all():
            s.delete(p)
        v = Video(key=f"pe:{worker.time.monotonic_ns()}", url="u", title="t", status="done")
        s.add(v)
        s.commit()
        clips = [Clip(video_id=v.id, group=f"pe{i}", start=i * 100, end=i * 100 + 30, score=0.9 - i / 10,
                      title=f"GTA 6 : essai {i}", path=clip_file()) for i in range(2)]
        s.add_all(clips)
        s.commit()
        for c in clips:
            s.add_all([Post(clip_id=c.id, platform="youtube"), Post(clip_id=c.id, platform="tiktok")])
        s.commit()
        ids = [c.id for c in clips]
    for p in platforms.PLATFORMS:
        platforms.set_enabled(p, True)
        platforms.block_until(p, None)
        worker.recovered(p)
    worker._cut.clear()
    monkeypatch.setattr(worker, "connected", lambda p: True)
    monkeypatch.setattr(worker, "description", lambda c, v: ("desc", []))
    monkeypatch.setattr(worker.notify, "send", lambda *a, **k: None)
    monkeypatch.setattr(worker.notify, "error", lambda *a, **k: None)
    monkeypatch.setattr(get_settings(), "min_minutes_between_posts", 0)
    monkeypatch.setattr(get_settings(), "publish_hours", "")
    yield ids
    for p in platforms.PLATFORMS:
        platforms.block_until(p, None)
        worker.recovered(p)
    worker._cut.clear()


def _post(cid, platform):
    with db.session() as s:
        return s.exec(worker.select(Post).where(Post.clip_id == cid, Post.platform == platform)).one()


def _raise(e):
    def f(*a, **k):
        raise e
    return f


def test_error_types():
    assert errors.is_transient(httpx.ConnectError("x")) and errors.is_transient(ConnectionResetError())
    assert errors.is_transient(TimeoutError()) and errors.is_transient(errors.Transient("x"))
    assert not errors.is_transient(RuntimeError("x")) and not errors.is_transient(FileNotFoundError("x"))
    assert not errors.is_transient(errors.Uncertain("x"))
    from googleapiclient.errors import HttpError

    class Resp(dict):
        reason = "r"
    r = Resp()
    r.status = 503
    assert errors.is_transient(HttpError(r, b"{}"))
    r.status = 400
    assert not errors.is_transient(HttpError(r, b"{}"))
    assert errors.is_limit("spam_risk_too_many_posts") and errors.is_limit("Daily posting limit reached")
    assert not errors.is_limit("privacy_level invalide") and not errors.is_limit("")


def test_outage_does_not_burn_the_queue(monkeypatch, pub):
    calls = []

    def down(*a, **k):
        calls.append(1)
        raise httpx.ConnectError("réseau coupé")
    monkeypatch.setitem(worker.PUBLISHERS, "tiktok", down)
    for _ in range(5):
        assert not worker.publish_once("tiktok")
    assert len(calls) == 1  # la plateforme attend au lieu d'enchaîner les échecs
    p = _post(pub[0], "tiktok")
    assert p.status == "pending" and p.attempts == 0 and p.error.startswith(worker.RETRY)
    for _ in range(4):  # la pause s'allonge : 2, 5, 15, 30, 60 min
        worker._retry_at.clear()
        worker.publish_once("tiktok")
    assert len(calls) == 5 and worker._failures["tiktok"] == 5
    assert [_post(c, "tiktok").status for c in pub] == ["pending", "pending"]
    worker._retry_at.clear()
    monkeypatch.setitem(worker.PUBLISHERS, "tiktok", lambda *a, **k: "ok")
    assert worker.publish_once("tiktok") and "tiktok" not in worker._failures


def test_forced_clip_stays_forced_after_outage(monkeypatch, pub):
    with db.session() as s:
        p = s.get(Post, _post(pub[0], "tiktok").id)
        p.error = curate.FORCED
        s.add(p)
        s.commit()
    monkeypatch.setitem(worker.PUBLISHERS, "tiktok", _raise(httpx.ReadTimeout("x")))
    worker.publish_once("tiktok")
    assert _post(pub[0], "tiktok").error == curate.FORCED


def test_real_refusal_still_gives_up_after_three_tries(monkeypatch, pub):
    monkeypatch.setitem(worker.PUBLISHERS, "tiktok", _raise(RuntimeError("vidéo refusée")))
    for _ in range(3):
        worker._retry_at.clear()
        worker.publish_once("tiktok")
    p = _post(pub[0], "tiktok")
    assert p.status == "failed" and p.attempts == 3 and _post(pub[1], "tiktok").status == "pending"


def test_missing_file_and_broken_description_do_not_block(monkeypatch, pub):
    with db.session() as s:
        c = s.get(Clip, pub[0])
        c.path = "/absent.mp4"
        s.add(c)
        s.commit()
    monkeypatch.setattr(worker, "description", _raise(ValueError("cassé")))
    worker.publish_once("tiktok")
    assert _post(pub[0], "tiktok").status == "failed"  # inutile de réessayer, et pas de pause
    worker.publish_once("tiktok")
    p = _post(pub[1], "tiktok")
    assert p.status == "pending" and p.attempts == 1  # plus jamais coincé en « publishing »


def test_rate_limit_pauses_the_platform(monkeypatch, pub):
    monkeypatch.setitem(worker.PUBLISHERS, "tiktok", _raise(errors.RateLimited("HTTP 429", 1800)))
    assert not worker.publish_once("tiktok")
    p = _post(pub[0], "tiktok")
    assert p.status == "pending" and p.attempts == 0
    left = platforms.blocked_until("tiktok") - worker.now()
    assert timedelta(minutes=28) < left <= timedelta(minutes=30)
    assert platforms.blocked_until("youtube") is None


def test_uncertain_is_never_sent_again(monkeypatch, pub):
    monkeypatch.setitem(worker.PUBLISHERS, "tiktok", _raise(errors.Uncertain("coupée, vérifie")))
    worker.publish_once("tiktok")
    p = _post(pub[0], "tiktok")
    assert p.status == "failed" and "vérifie" in p.error


def test_tiktok_cap_counts_the_last_24_hours(monkeypatch, pub):
    monkeypatch.setattr(tiktok, "via_service", lambda: True)
    monkeypatch.setattr(get_settings(), "tiktok_daily_max", 2)
    monkeypatch.setattr(worker, "used_today", lambda s, p: 0)  # minuit vient de passer
    with db.session() as s:
        assert worker.rolling_left(s, "tiktok") == 2 and worker.rolling_left(s, "youtube") is None
        for h in (5, 23, 25):
            s.add(Post(clip_id=pub[0], platform="tiktok", status="published",
                       published_at=worker.now() - timedelta(hours=h)))
        s.commit()
        assert worker.rolling_left(s, "tiktok") == 0 and not worker.can_post(s, "tiktok")


def test_id_is_saved_during_the_upload(monkeypatch, pub):
    seen = {}

    def send(clip, d, t, on_created=None, key=""):
        on_created("z1")
        p = _post(clip.id, "tiktok")
        seen.update(status=p.status, remote=p.remote_id, key=key)
        raise RuntimeError("TikTok a refusé")
    monkeypatch.setitem(worker.PUBLISHERS, "tiktok", send)
    worker.publish_once("tiktok")
    assert seen["status"] == "publishing" and seen["remote"] == "z1" and seen["key"]
    p = _post(pub[0], "tiktok")
    assert p.remote_id == "" and p.published_at is None and p.status == "pending"


def _interrupted(cid, platform, remote=""):
    with db.session() as s:
        p = s.get(Post, _post(cid, platform).id)
        p.status, p.remote_id, p.attempts = "publishing", remote, 1
        s.add(p)
        s.commit()


def test_restart_during_upload_does_not_post_twice(monkeypatch, pub):
    monkeypatch.setattr(tiktok, "via_zernio", lambda: True)
    monkeypatch.setattr(tiktok, "zernio_state", lambda pid: {"ok": "published", "ko": "failed"}[pid])
    _interrupted(pub[0], "tiktok", "ok")
    _interrupted(pub[1], "tiktok", "ko")
    monkeypatch.setattr(youtube, "find_upload", lambda title: "yt9" if "essai 0" in title else "")
    _interrupted(pub[0], "youtube")
    _interrupted(pub[1], "youtube")
    assert worker.recover_publishing() == 2
    a, b = (_post(c, "tiktok") for c in pub)
    assert a.status == "published" and a.remote_id == "ok" and a.published_at
    assert b.status == "pending" and b.remote_id == "" and b.attempts == 0
    a, b = (_post(c, "youtube") for c in pub)
    assert a.status == "published" and a.remote_id == "yt9" and b.status == "pending"


def test_restart_without_network_keeps_the_saved_id(monkeypatch, pub):
    monkeypatch.setattr(tiktok, "via_zernio", lambda: True)
    monkeypatch.setattr(tiktok, "zernio_state", _raise(httpx.ConnectError("x")))
    _interrupted(pub[0], "tiktok", "z7")
    worker.recover_publishing()
    assert _post(pub[0], "tiktok").status == "published"


def test_youtube_retry_looks_for_the_lost_upload(monkeypatch, pub):
    monkeypatch.setitem(worker.PUBLISHERS, "youtube", _raise(ConnectionResetError("coupé")))
    looked = []
    monkeypatch.setattr(youtube, "find_upload", lambda title: looked.append(title) or "yt1")
    worker.publish_once("youtube")
    assert not looked  # 1er essai : rien à chercher
    worker._retry_at.clear()
    assert worker.publish_once("youtube")  # déjà en ligne : pas de 2e envoi
    assert looked and _post(pub[0], "youtube").remote_id == "yt1"
    # même titre mais vidéo d'un autre clip : on ne la confond pas
    with db.session() as s:
        assert worker.already_online("youtube", s.get(Clip, pub[1]), []) == ""


def test_find_upload(monkeypatch):
    class Req:
        def __init__(self, body):
            self.body = body

        def execute(self, **k):
            return self.body

    class YT:
        def channels(self):
            return self

        def playlistItems(self):
            return self

        def list(self, **k):
            if "mine" in k:
                return Req({"items": [{"contentDetails": {"relatedPlaylists": {"uploads": "UU1"}}}]})
            assert k["playlistId"] == "UU1"
            return Req({"items": [{"snippet": {"title": "Autre", "resourceId": {"videoId": "a"}}},
                                  {"snippet": {"title": "GTA 6 : oui", "resourceId": {"videoId": "b"}}}]})
    monkeypatch.setattr(youtube, "_yt", lambda: YT())
    assert youtube.find_upload("GTA 6 : oui") == "b" and youtube.find_upload("GTA 6 : non") == ""


class _Resp:
    def __init__(self, code, body, headers=None):
        self.status_code, self._b, self.text, self.headers = code, body, str(body), headers or {}

    def json(self):
        return self._b


class _Http:
    def __init__(self, *posts):
        self.posts, self.keys = list(posts), []

    def post(self, url, headers=None, json=None, timeout=None):
        self.keys.append(headers.get("Idempotency-Key"))
        return self.posts.pop(0)


def _z(status):
    return {"_id": "p1", "status": status, "platforms": [{"platform": "tiktok", "status": status}]}


def test_zernio_same_key_for_the_same_send(monkeypatch):
    http = _Http(_Resp(201, {"post": _z("publishing")}), _Resp(201, {"post": _z("publishing")}),
                 _Resp(201, {"post": _z("publishing")}))
    tiktok._zernio_create(http, {}, "clip-1")
    tiktok._zernio_create(http, {}, "clip-1")
    tiktok._zernio_create(http, {}, "clip-2")
    assert http.keys[0] == http.keys[1] != http.keys[2]


def test_zernio_new_key_only_after_a_confirmed_failure():
    replay = "Post already exists (idempotent retry)"
    http = _Http(_Resp(200, {"message": replay, "post": _z("published")}))
    assert tiktok._zernio_create(http, {}, "k")["post"]["status"] == "published" and len(http.keys) == 1
    http = _Http(_Resp(200, {"message": replay, "post": _z("failed")}), _Resp(201, {"post": _z("publishing")}))
    assert tiktok._zernio_create(http, {}, "k")["post"]["status"] == "publishing"
    assert len(set(http.keys)) == 2


def test_zernio_error_mapping():
    with pytest.raises(errors.RateLimited) as e:
        tiktok._zernio_create(_Http(_Resp(429, {"error": "slow", "details": {"retryAfterSeconds": 90}})), {}, "k")
    assert e.value.retry_after == 90
    with pytest.raises(errors.RateLimited) as e:
        tiktok._zernio_create(_Http(_Resp(429, {}, {"retry-after": "12"})), {}, "k")
    assert e.value.retry_after == 12
    with pytest.raises(errors.Transient):
        tiktok._zernio_create(_Http(_Resp(503, {"error": "indispo"})), {}, "k")
    with pytest.raises(errors.Transient):  # la 1re demande est encore en cours chez Zernio
        tiktok._zernio_create(_Http(_Resp(409, {"error": "idempotency_conflict"})), {}, "k")
    dup = tiktok._zernio_create(_Http(_Resp(409, {"error": "dup", "details": {"existingPostId": "p5"}})), {}, "k")
    assert dup["post"]["_id"] == "p5"
    with pytest.raises(RuntimeError) as e:
        tiktok._zernio_create(_Http(_Resp(400, {"error": "mauvais"})), {}, "k")
    assert not errors.is_transient(e.value)


def test_curate_does_not_cancel_a_clip_posted_meanwhile(monkeypatch, pub):
    """La relecture dure : pendant ce temps l'utilisateur a pu poster le clip à la main."""
    monkeypatch.setattr(get_settings(), "queue_max_hours", 1)
    pid = _post(pub[0], "tiktok").id
    with db.session() as s:
        for c in (s.get(Clip, i) for i in pub):
            c.created_at = worker.now() - timedelta(hours=100)
            s.add(c)
        s.commit()
    real = curate.reason

    def slow(clip, *a, **k):
        if clip.id == pub[0]:
            with db.session() as s:
                p = s.get(Post, pid)
                p.status = "manual"
                s.add(p)
                s.commit()
        return real(clip, *a, **k)
    monkeypatch.setattr(curate, "reason", slow)
    curate.run()
    assert _post(pub[0], "tiktok").status == "manual"
    assert _post(pub[1], "tiktok").status == "cancelled"
