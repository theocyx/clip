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
    assert tiktok.configured() and worker.connected("tiktok") and tiktok.stats(["123"]) == {}


def test_zernio_upload_and_poll(monkeypatch, tmp_path):
    _on(monkeypatch)
    path = _setup(monkeypatch, tmp_path, [
        {"post": {"_id": "p1", "status": "publishing", "platforms": [{"platform": "tiktok", "status": "publishing"}]}},
        {"post": {"_id": "p1", "status": "published",
                  "platforms": [{"platform": "tiktok", "status": "published", "platformPostId": "7401"}]}}])
    assert tiktok.upload(path, "Titre #gta6", cover_ms=0) == "7401"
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
