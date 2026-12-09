import httpx

from app import worker
from app.config import get_settings
from app.publish import tiktok


def _on(monkeypatch, key="sk_test", account=""):
    s = get_settings()
    monkeypatch.setattr(s, "zernio_api_key", key)
    monkeypatch.setattr(s, "zernio_account_id", account)
    monkeypatch.setattr(s, "uploadpost_api_key", "up")
    monkeypatch.setattr(s, "uploadpost_user", "clip")


class _Resp:
    def __init__(self, code, body):
        self.status_code, self._b, self.text = code, body, str(body)

    def json(self):
        return self._b


class _Client:
    posts = []      # réponses successives de POST /posts puis GET /posts/{id}
    calls = []

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def close(self):
        pass

    def get(self, url, headers=None, params=None):
        _Client.calls.append(("GET", url, headers, None))
        if url.endswith("/accounts"):
            return _Resp(200, {"accounts": [{"_id": "yt1", "platform": "youtube"},
                                            {"_id": "tt1", "platform": "tiktok", "isActive": True}]})
        return _Resp(200, _Client.posts.pop(0))

    def post(self, url, headers=None, json=None, timeout=None):
        _Client.calls.append(("POST", url, headers, json))
        if url.endswith("/media/presign"):
            return _Resp(200, {"uploadUrl": "https://s3/put", "publicUrl": "https://cdn/c.mp4"})
        return _Resp(201, _Client.posts.pop(0))

    def put(self, url, content=None, headers=None, timeout=None):
        _Client.calls.append(("PUT", url, headers, None))
        return _Resp(200, {})


def _setup(monkeypatch, tmp_path, posts):
    monkeypatch.setattr(httpx, "Client", _Client)
    monkeypatch.setattr(tiktok.time, "sleep", lambda s: None)
    _Client.posts, _Client.calls = posts, []
    f = tmp_path / "c.mp4"
    f.write_bytes(b"x")
    return str(f)


def test_zernio_takes_priority(monkeypatch):
    _on(monkeypatch, "")
    assert not tiktok.via_zernio() and tiktok.via_uploadpost()
    _on(monkeypatch)
    assert tiktok.via_zernio() and not tiktok.via_uploadpost()
    assert tiktok.configured() and worker.connected("tiktok") and tiktok.stats([]) == {}


def test_zernio_upload_and_poll(monkeypatch, tmp_path):
    _on(monkeypatch)
    path = _setup(monkeypatch, tmp_path, [
        {"post": {"_id": "p1", "status": "publishing", "platforms": [{"platform": "tiktok", "status": "publishing"}]}},
        {"post": {"_id": "p1", "status": "published",
                  "platforms": [{"platform": "tiktok", "status": "published", "platformPostId": "7401"}]}}])
    assert tiktok.upload(path, "Titre #gta6", cover_ms=0) == "p1"  # id Zernio, celui que reconnaissent les stats
    kinds = [(m, u.rsplit("/", 1)[-1]) for m, u, _, _ in _Client.calls]
    assert kinds == [("GET", "accounts"), ("POST", "presign"), ("PUT", "put"), ("POST", "posts"), ("GET", "p1")]
    put = _Client.calls[2]
    assert "Authorization" not in put[2]
    _, url, headers, body = _Client.calls[3]
    assert headers["Authorization"] == "Bearer sk_test"
    assert body["platforms"] == [{"platform": "tiktok", "accountId": "tt1"}] and body["publishNow"] is True
    assert body["mediaItems"][0]["url"] == "https://cdn/c.mp4"
    ts = body["tiktokSettings"]
    assert ts["privacyLevel"] == "PUBLIC_TO_EVERYONE" and ts["videoCoverTimestampMs"] == 0
    assert ts["contentPreviewConfirmed"] and ts["expressConsentGiven"]


def test_zernio_failure_raises(monkeypatch, tmp_path):
    _on(monkeypatch, account="tt9")
    path = _setup(monkeypatch, tmp_path, [
        {"post": {"_id": "p2", "status": "failed",
                  "platforms": [{"platform": "tiktok", "status": "failed", "errorMessage": "privacy_level invalide"}]}}])
    try:
        tiktok.upload(path, "t")
        assert False
    except RuntimeError as e:
        assert "privacy_level invalide" in str(e)
    assert _Client.calls[0][1].endswith("/media/presign")  # compte donné : pas de recherche


def test_zernio_no_tiktok_account(monkeypatch, tmp_path):
    _on(monkeypatch, account="nope")
    monkeypatch.setattr(httpx, "Client", _Client)
    try:
        tiktok.zernio_account()
        assert False
    except RuntimeError as e:
        assert "aucun compte TikTok" in str(e)


class _StatsClient(_Client):
    pages = []

    def get(self, url, headers=None, params=None):
        _Client.calls.append(("GET", url, headers, params))
        if url.endswith("/accounts"):
            return super().get(url, headers, params)
        return _Resp(*_StatsClient.pages.pop(0))


def test_zernio_post_stats(monkeypatch):
    _on(monkeypatch)
    monkeypatch.setattr(httpx, "Client", _StatsClient)
    _Client.calls = []
    _StatsClient.pages = [
        (200, {"hasAnalyticsAccess": True, "pagination": {"page": 1, "pages": 2}, "posts": [
            {"postId": "p1", "platformAnalytics": [{"platform": "tiktok", "platformPostId": "7401",
                                                    "analytics": {"views": 1200, "likes": 80, "comments": 4, "shares": 2}}]},
            {"postId": "pX", "analytics": {"views": 5}}]}),
        (200, {"hasAnalyticsAccess": True, "pagination": {"page": 2, "pages": 2}, "posts": [
            {"postId": "p2", "analytics": {"views": 300, "likes": 9}}]})]
    out = tiktok.stats(["7401", "p2", "zernio"])
    assert out == {"7401": {"views": 1200, "likes": 80, "comments": 4, "shares": 2},
                   "p2": {"views": 300, "likes": 9, "comments": 0, "shares": 0}}
    assert _Client.calls[0][3]["platform"] == "tiktok"
    _StatsClient.pages = [(402, {"code": "analytics_addon_required"})]
    try:
        tiktok.stats(["7401"])
        assert False
    except RuntimeError as e:
        assert "Analytics" in str(e)


def test_zernio_account_insights_and_stats_page(monkeypatch):
    import json

    from app import growth, platforms
    _on(monkeypatch)
    monkeypatch.setattr(httpx, "Client", _StatsClient)
    _StatsClient.pages = [(200, {"success": True, "metrics": {
        "follower_count": {"values": [{"date": "2026-12-01", "value": 900}, {"date": "2026-12-05", "value": 1000}]},
        "video_views": {"values": [{"date": "2026-12-05", "value": 4000}]}},
        "unavailableMetrics": [{"metric": "likes", "message": "likes indisponible"}]})]
    platforms._put(growth.TT_HIST_KEY, "")
    assert growth.tiktok_snapshot() == 2
    hist = growth.tiktok_history()
    assert hist["2026-12-05"] == {"subs": 1000, "views": 4000} and hist["2026-12-01"] == {"subs": 900}
    st = growth.tiktok_status()
    assert st["subs"] == 1000 and st["rate"] == 25 and st["msg"] == "likes indisponible" and not st["eligible"]
    platforms._put(growth.TT_HIST_KEY, json.dumps({}))
    platforms._put(growth.TT_MSG_KEY, "")


def test_tiktok_manual_entry_and_views_eta():
    import json

    from app import growth, platforms
    platforms._put(growth.TT_HIST_KEY, "")
    growth.tiktok_manual(1948, 0)
    st = growth.tiktok_status()
    assert st["subs"] == 1948 and st["views_30"] == 0 and st["views_src"] == "appli" and st["views_eta"] is None
    assert st["views_need"] > 3333 and not st["eligible"]
    growth.tiktok_manual(None, 120_000)  # garde les abonnés, met à jour les vues
    st = growth.tiktok_status()
    assert st["subs"] == 1948 and st["views_30"] == 120_000 and st["views_eta"] == 0

    from fastapi.testclient import TestClient

    from app.web import main, mfa
    client = TestClient(main.app)
    client.cookies.set(mfa.SESSION_COOKIE, mfa.make_token("session", 3600))
    r = client.post("/stats/tiktok", data={"subs": "2 100", "views30": ""}, follow_redirects=False)
    assert r.status_code in (302, 303) and growth.tiktok_status()["subs"] == 2100
    r = client.get("/stats")
    assert r.status_code == 200 and "chiffre TikTok saisi le" in r.text and "2 100" in r.text
    platforms._put(growth.TT_HIST_KEY, json.dumps({}))


def test_zernio_date_range_max_88_days(monkeypatch):
    from datetime import date

    _on(monkeypatch)
    monkeypatch.setattr(httpx, "Client", _StatsClient)
    _Client.calls.clear()
    _StatsClient.pages = [(200, {"metrics": {}}), (200, {"posts": []})]
    tiktok.zernio_insights(365)
    tiktok.zernio_stats(["x"], days=365)
    for _m, _u, _h, p in [c for c in _Client.calls if "fromDate" in (c[3] or {})]:
        assert (date.fromisoformat(p["toDate"]) - date.fromisoformat(p["fromDate"])).days <= 88


def test_manual_subs_beat_zernio_zero(monkeypatch):
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from app import growth, platforms
    from app.config import get_settings
    _on(monkeypatch)
    monkeypatch.setattr(httpx, "Client", _StatsClient)
    platforms._put(growth.TT_HIST_KEY, "")
    growth.tiktok_manual(1948, None)
    today = datetime.now(ZoneInfo(get_settings().timezone)).date().isoformat()
    _StatsClient.pages = [(200, {"metrics": {"follower_count": {"values": [
        {"date": "2026-11-20", "value": 0}, {"date": today, "value": 0}]}}})]
    growth.tiktok_snapshot()
    st = growth.tiktok_status()
    assert st["subs"] == 1948 and st["man_subs"] == 1948

    from fastapi.testclient import TestClient

    from app.web import main, mfa
    client = TestClient(main.app)
    client.cookies.set(mfa.SESSION_COOKIE, mfa.make_token("session", 3600))
    r = client.post("/stats/tiktok", data={"subs": "", "views30": ""})
    assert r.status_code == 400 and "charset=utf-8" in r.headers["content-type"]
    assert r.json()["detail"] == "Rien à enregistrer"
    page = client.get("/stats").text
    assert 'value="1948"' in page and 'id="tt-form"' in page
    platforms._put(growth.TT_HIST_KEY, json.dumps({}))


def test_relink_tiktok_provisional_ids(monkeypatch):
    from datetime import timedelta

    from app import db, learning
    from app.models import Clip, Post, Video, now
    _on(monkeypatch)
    t0 = now().replace(microsecond=0)
    with db.session() as s:
        v = Video(key="relink:1", url="u", title="v", status="done")
        s.add(v); s.commit(); s.refresh(v)
        c = Clip(video_id=v.id, group="relink", start=0, end=30, title="t", path="")
        s.add(c); s.commit(); s.refresh(c)
        p1 = Post(clip_id=c.id, platform="tiktok", status="published", remote_id="v_pub_url~v2.111",
                  published_at=t0 - timedelta(hours=2))
        p2 = Post(clip_id=c.id, platform="tiktok", status="published", remote_id="v_pub_url~v2.222",
                  published_at=t0 - timedelta(hours=1))
        s.add(p1); s.add(p2); s.commit(); s.refresh(p1); s.refresh(p2)
        posts = [p1, p2]
    z = lambda dt: dt.isoformat() + "Z"
    monkeypatch.setattr(httpx, "Client", _StatsClient)
    _StatsClient.pages = [(200, {"posts": [
        {"_id": "a1", "latePostId": "L1", "publishedAt": z(t0 - timedelta(hours=2, minutes=3))},
        {"_id": "a2", "latePostId": "L2", "publishedAt": z(t0 - timedelta(minutes=58))},
        {"_id": "a3", "latePostId": "L3", "publishedAt": z(t0 - timedelta(hours=5))}],
        "pagination": {"pages": 1}})]
    assert learning.relink_tiktok(posts) == 2
    with db.session() as s:
        assert s.get(Post, p1.id).remote_id == "L1" and s.get(Post, p2.id).remote_id == "L2"


def test_views_per_day_ignores_backfill_and_lag(monkeypatch):
    import json
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from app import growth, platforms
    from app.config import get_settings
    today = datetime.now(ZoneInfo(get_settings().timezone)).date()
    d = lambda k: (today - timedelta(days=k)).isoformat()
    hist = {d(k): {"views": 0} for k in range(5, 20)}
    hist[d(2)] = {"views": 6850}   # tout l'historique d'un coup
    hist[d(1)] = {"views": 0}      # pas encore compté par TikTok
    platforms._put(growth.TT_HIST_KEY, json.dumps(hist))
    st = growth.tiktok_status()
    assert st["views_30"] == 6850 and round(st["views_day"]) == round(6850 / 30)
    platforms._put(growth.TT_HIST_KEY, json.dumps({}))


def test_youtube_text_strips_angle_brackets_and_fits_bytes():
    from app.publish import youtube
    out = youtube._yt_text("Extrait de : 🔥 -> Le MARATHON <JOUR 9>", 4900)
    assert "<" not in out and ">" not in out and "MARATHON" in out
    long = youtube._yt_text("é🔥" * 3000, 4900)
    assert len(long.encode("utf-8")) <= 4900


def test_views_30_takes_video_sum_when_account_lags(monkeypatch):
    import json
    from datetime import timedelta

    from app import db, growth, platforms
    from app.models import Clip, Post, PostStat, Video, now
    platforms._put(growth.TT_HIST_KEY, json.dumps({}))
    with db.session() as s:
        v = Video(key="ttsum:1", url="u", title="v", status="done")
        s.add(v); s.commit(); s.refresh(v)
        c = Clip(video_id=v.id, group="ttsum", start=0, end=30, title="t", path="")
        s.add(c); s.commit(); s.refresh(c)
        p = Post(clip_id=c.id, platform="tiktok", status="published", remote_id="Z9",
                 published_at=now() - timedelta(days=2))
        s.add(p); s.commit(); s.refresh(p)
        s.add(PostStat(post_id=p.id, fetched_at=now(), views=16_000, likes=1, comments=0)); s.commit()
    st = growth.tiktok_status()
    assert st["views_30"] >= 16_000 and st["views_src"] == "vidéos" and st["views_day"] > 16_000 / 30


def test_tiktok_daily_views_from_video_stats():
    import json
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from app import db, growth, platforms
    from app.config import get_settings
    from app.models import Clip, Post, PostStat, Video
    tz, utc = ZoneInfo(get_settings().timezone), ZoneInfo("UTC")
    today = datetime.now(tz).date()
    loc = lambda d, h: datetime.combine(d, datetime.min.time(), tz).replace(hour=h).astimezone(utc).replace(tzinfo=None)
    y = today - timedelta(days=1)
    platforms._put(growth.TT_HIST_KEY, json.dumps({y.isoformat(): {"views": 0}}))  # Zernio en retard
    g0 = growth.tiktok_video_gains(10)
    r0 = {r["day"]: r["tt_views"] or 0 for r in growth.daily(10)}
    with db.session() as s:
        v = Video(key="ttday:1", url="u", title="v", status="done")
        s.add(v); s.commit(); s.refresh(v)
        c = Clip(video_id=v.id, group="ttday", start=0, end=30, title="t", path="")
        s.add(c); s.commit(); s.refresh(c)
        p = Post(clip_id=c.id, platform="tiktok", status="published", remote_id="ZD", published_at=loc(y, 12))
        s.add(p); s.commit(); s.refresh(p)
        s.add(PostStat(post_id=p.id, fetched_at=loc(today, 0), views=1200, likes=0, comments=0))
        s.add(PostStat(post_id=p.id, fetched_at=loc(today, 0) + timedelta(minutes=1), views=1500, likes=0, comments=0))
        s.commit()
    g = growth.tiktok_video_gains(10)
    yd, td = y.isoformat(), today.isoformat()
    assert round(g[yd] - g0.get(yd, 0)) == 1200 and round(g[td] - g0.get(td, 0)) == 300
    rows = {r["day"]: r for r in growth.daily(10)}
    assert rows[yd]["tt_views"] - r0[yd] in (1199, 1200, 1201) and rows[td]["tt_views"] - r0[td] in (299, 300, 301)
    platforms._put(growth.TT_HIST_KEY, json.dumps({}))


def test_youtube_daily_views_from_video_stats_and_refresh_button():
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from fastapi.testclient import TestClient

    from app import db, growth
    from app.config import get_settings
    from app.models import Clip, Post, PostStat, Video
    from app.web import main, mfa
    tz, utc = ZoneInfo(get_settings().timezone), ZoneInfo("UTC")
    today = datetime.now(tz).date()
    loc = lambda d, h: datetime.combine(d, datetime.min.time(), tz).replace(hour=h).astimezone(utc).replace(tzinfo=None)
    r0 = {r["day"]: r["views"] or 0 for r in growth.daily(5)}
    with db.session() as s:
        v = Video(key="ytday:1", url="u", title="v", status="done")
        s.add(v); s.commit(); s.refresh(v)
        c = Clip(video_id=v.id, group="ytday", start=0, end=30, title="t", path="")
        s.add(c); s.commit(); s.refresh(c)
        p = Post(clip_id=c.id, platform="youtube", status="published", remote_id="YD", published_at=loc(today, 0))
        s.add(p); s.commit(); s.refresh(p)
        s.add(PostStat(post_id=p.id, fetched_at=loc(today, 0) + timedelta(seconds=1), views=800, likes=0, comments=0))
        s.commit()
    td = today.isoformat()
    assert growth.daily(5)[-1]["day"] == td and {r["day"]: r["views"] for r in growth.daily(5)}[td] >= r0[td] + 799
    client = TestClient(main.app)
    client.cookies.set(mfa.SESSION_COOKIE, mfa.make_token("session", 3600))
    assert "Mettre à jour les stats YouTube et TikTok" in client.get("/stats").text
