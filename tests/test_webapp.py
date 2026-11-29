"""Appli sur l'écran d'accueil de l'iPhone (manifest, icônes, service worker, mise en page mobile)."""
import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from app.web.main import app, auth

client = TestClient(app)


def _png_size(r):
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    return Image.open(io.BytesIO(r.content)).size


def test_manifest_public_and_standalone():
    r = client.get("/manifest.webmanifest", follow_redirects=False)
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/manifest+json")
    m = json.loads(r.text)
    assert m["display"] == "standalone" and m["start_url"] == "/" and m["short_name"] == "Clip"
    sizes = {i["sizes"] for i in m["icons"]}
    assert {"192x192", "512x512"} <= sizes
    assert any(i.get("purpose") == "maskable" for i in m["icons"])
    for i in m["icons"]:
        w, h = _png_size(client.get(i["src"], follow_redirects=False))
        assert f"{w}x{h}" == i["sizes"]


def test_apple_touch_icon_public():
    for path in ("/apple-touch-icon.png", "/apple-touch-icon-precomposed.png"):
        assert _png_size(client.get(path, follow_redirects=False)) == (180, 180)
    assert client.get("/favicon.ico", follow_redirects=False).status_code == 200


def test_service_worker_and_offline_page():
    r = client.get("/sw.js", follow_redirects=False)
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert "/offline" in r.text and "r.mode !== 'navigate'" in r.text  # ne touche qu'aux pages, jamais aux envois
    r = client.get("/offline", follow_redirects=False)
    assert r.status_code == 200 and "Réessayer" in r.text


def test_static_files_do_not_open_the_admin():
    assert client.get("/static/../main.py", follow_redirects=False).status_code == 404
    assert client.get("/clips", follow_redirects=False).status_code == 303


def test_login_page_is_installable():
    html = client.get("/login").text
    for tag in ('rel="manifest"', 'rel="apple-touch-icon"', 'name="apple-mobile-web-app-capable" content="yes"',
                'apple-mobile-web-app-status-bar-style', 'viewport-fit=cover'):
        assert tag in html, tag
    assert 'class="tabs"' not in html  # pas d'onglets avant la connexion


def test_tab_bar_marks_current_page():
    app.dependency_overrides[auth] = lambda: None
    try:
        html = client.get("/sources").text
    finally:
        app.dependency_overrides.pop(auth, None)
    assert 'class="tabs"' in html
    assert '<a href="/sources" class="on" aria-current="page">' in html
    assert '<a href="/" class="on"' not in html
    assert 'class="list"' in html


def test_loading_bar_on_pages():
    html = client.get("/login").text
    assert 'class="loadbar"' in html and "classList.add('loading')" in html


def test_latest_stats_keeps_last_reading_per_post():
    from datetime import timedelta

    from app import db, learning
    from app.models import Clip, Post, PostStat, Video, now

    t = now()
    with db.session() as s:
        v = Video(key="latest-test", url="u")
        s.add(v)
        s.commit()
        c = Clip(video_id=v.id, group="latest-test", start=0, end=30)
        s.add(c)
        s.commit()
        a, b, e = (Post(clip_id=c.id, platform="youtube") for _ in range(3))
        s.add_all([a, b, e])
        s.commit()
        s.add_all([PostStat(post_id=a.id, fetched_at=t - timedelta(hours=5), views=1),
                   PostStat(post_id=a.id, fetched_at=t - timedelta(hours=1), views=3),
                   PostStat(post_id=a.id, fetched_at=t - timedelta(hours=3), views=2),  # ajouté après, plus ancien
                   PostStat(post_id=b.id, fetched_at=t, views=7)])
        s.commit()
        ids = (a.id, b.id, e.id)
    last = learning.latest_stats(ids)
    assert {k: st.views for k, st in last.items()} == {ids[0]: 3, ids[1]: 7}
    assert learning.latest_stats([]) == {}


def test_reuse_rows_reads_once_per_page(monkeypatch):
    from app import learning

    calls = []
    monkeypatch.setattr(learning, "_read_rows_at_age", lambda: calls.append(1) or {})
    with learning.reuse_rows():
        learning.performances()
        learning.engagement()
    assert len(calls) == 1
    learning.performances()
    learning.performances()
    assert len(calls) == 3  # hors d'une page, toujours relu


def test_stats_page_renders():
    app.dependency_overrides[auth] = lambda: None
    try:
        r = client.get("/stats")
    finally:
        app.dependency_overrides.pop(auth, None)
    assert r.status_code == 200 and '<a href="/stats" class="on"' in r.text
