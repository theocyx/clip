import httpx

from app import worker
from app.config import get_settings
from app.publish import tiktok


def _on(monkeypatch, key="k", user="clip"):
    s = get_settings()
    monkeypatch.setattr(s, "uploadpost_api_key", key)
    monkeypatch.setattr(s, "uploadpost_user", user)


def test_uploadpost_makes_tiktok_connected(monkeypatch):
    _on(monkeypatch, "", "")
    assert not tiktok.via_uploadpost()
    _on(monkeypatch)
    assert tiktok.via_uploadpost() and tiktok.configured() and worker.connected("tiktok")
    assert tiktok.stats(["123"]) == {}


class _Resp:
    def __init__(self, code, body):
        self.status_code, self._b, self.text = code, body, str(body)

    def json(self):
        return self._b


class _Client:
    statuses = []
    sent = {}

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, url, headers=None, data=None, files=None, timeout=None):
        _Client.sent = {"url": url, "headers": headers, "data": data, "file": files["video"][0]}
        return _Resp(200, {"success": True, "request_id": "r1"})

    def get(self, url, headers=None, params=None):
        return _Resp(200, _Client.statuses.pop(0))


def test_uploadpost_upload_and_poll(monkeypatch, tmp_path):
    _on(monkeypatch)
    f = tmp_path / "c.mp4"
    f.write_bytes(b"x")
    monkeypatch.setattr(httpx, "Client", _Client)
    monkeypatch.setattr(tiktok.time, "sleep", lambda s: None)
    _Client.statuses = [{"status": "processing", "results": []},
                        {"status": "completed", "results": [{"platform": "tiktok", "success": True,
                                                             "status": "completed", "platform_post_id": "7401"}]}]
    assert tiktok.upload(str(f), "Titre #gta6", cover_ms=0) == "7401"
    d = _Client.sent
    assert d["url"].endswith("/upload") and d["headers"]["Authorization"] == "Apikey k"
    assert d["data"]["user"] == "clip" and d["data"]["platform[]"] == "tiktok"
    assert d["data"]["privacy_level"] == "PUBLIC_TO_EVERYONE" and d["data"]["cover_timestamp"] == "0"


def test_uploadpost_failure_raises(monkeypatch, tmp_path):
    _on(monkeypatch)
    f = tmp_path / "c.mp4"
    f.write_bytes(b"x")
    monkeypatch.setattr(httpx, "Client", _Client)
    monkeypatch.setattr(tiktok.time, "sleep", lambda s: None)
    _Client.statuses = [{"status": "failed", "results": [{"platform": "tiktok", "status": "failed",
                                                          "message": "tiktok_privacy_unavailable"}]}]
    try:
        tiktok.upload(str(f), "t")
        assert False
    except RuntimeError as e:
        assert "tiktok_privacy_unavailable" in str(e)
