"""Plus de Shorts par jour sans passer pour du spam : rythme auto, streamers variés, titres jamais répétés."""
import json
from datetime import timedelta

from app import db, pace, platforms, worker
from app.models import Clip, Post, PostStat, Source, Video, now
from app.pipeline import engage


def _pace_on(monkeypatch, **kw):
    cfg = pace.get_settings()
    for k, v in {"pace": True, "pace_start": 12, "pace_min": 8, "pace_max": 16, "pace_step": 2,
                 "pace_step_hours": 48, "pace_min_n": 8, "pace_keep": 0.85, "pace_drop": 0.75,
                 "pace_crash": 0.5, **kw}.items():
        monkeypatch.setattr(cfg, k, v)
    platforms._put(pace.KEY, None)
    monkeypatch.setattr(pace.notify, "send", lambda text: sent.append(text) or True)
    sent.clear()
    return cfg


sent: list[str] = []


def test_decide(monkeypatch):
    _pace_on(monkeypatch)
    assert pace.decide(12, 300, 300, 12)[0] == 14  # les vues tiennent et le plafond a servi : on monte
    assert pace.decide(12, 260, 300, 11)[0] == 14  # 87 %, une place perdue à l'arrondi : on monte
    lvl, why = pace.decide(12, 300, 300, 7)
    assert lvl == 12 and "pas été atteint" in why  # pas assez de clips : monter ne servirait à rien
    assert pace.decide(16, 400, 300, 16)[0] == 16  # maximum
    assert pace.decide(14, 210, 300, 14)[0] == 12  # 70 % : un cran plus bas
    lvl, why = pace.decide(16, 100, 300, 16)
    assert lvl == 8 and "spam" in why  # effondrement : retour au plancher
    assert pace.decide(12, 240, 300, 12)[0] == 12  # 80 % : on garde
    assert pace.decide(8, 100, 300, 8)[0] == 8  # déjà au plancher


def test_level_drives_post_limit(monkeypatch):
    cfg = _pace_on(monkeypatch)
    monkeypatch.setattr(worker.gta6, "active", lambda: False)
    monkeypatch.setattr(platforms, "daily_limit", lambda p: None)
    monkeypatch.setattr(cfg, "max_posts_per_day", 100)
    assert worker.post_limit("youtube") == 12  # départ : 12 au lieu de 10
    platforms._put(pace.KEY, json.dumps({"level": 14, "since": now().isoformat(), "ref": 300}))
    assert worker.post_limit("youtube") == 14
    platforms._put(pace.KEY, json.dumps({"level": 40, "since": now().isoformat(), "ref": 300}))
    assert worker.post_limit("youtube") == 16  # jamais au-delà de PACE_MAX
    monkeypatch.setattr(cfg, "pace", False)
    monkeypatch.setattr(cfg, "daily_cap", 10)
    assert worker.post_limit("youtube") == 10  # rythme auto coupé : DAILY_CAP
    platforms._put(pace.KEY, None)


def test_update_ramps_up_then_brakes(monkeypatch):
    _pace_on(monkeypatch)
    views = {"v": []}
    monkeypatch.setattr(pace, "views_at_age", lambda a, b: views["v"])
    monkeypatch.setattr(pace, "reference", lambda at=None: 300.0)
    monkeypatch.setattr(pace, "published_yesterday", lambda at=None: 12)

    st = pace.update()
    assert st["level"] == 12 and st["ref"] == 300 and "départ" in st["reason"]
    assert pace.update()["level"] == 12  # moins de 48 h : on mesure

    later = now() + timedelta(hours=49)
    views["v"] = [250] * 5
    st = pace.update(later)
    assert st["level"] == 12 and "on attend" in st["reason"]  # 5/8 clips mesurés

    views["v"] = [280, 300, 320, 290, 310, 260, 330, 300]
    st = pace.update(later)
    assert st["level"] == 14 and st.get("changed") and sent and "12 → 14" in sent[-1]
    assert pace.update(later + timedelta(hours=1))["level"] == 14  # un seul changement par 48 h

    views["v"] = [90] * 8  # vues effondrées après la hausse
    st = pace.update(later + timedelta(hours=50))
    assert st["level"] == 8 and "📉" in sent[-1]
    assert [h["to"] for h in pace.status()["history"]] == [8, 14]
    platforms._put(pace.KEY, None)


def test_views_at_age_counts_gta_clips_at_24h():
    t0 = now() - timedelta(days=400)  # fenêtre à part : aucun autre test n'y publie
    with db.session() as s:
        gta = Video(key="pace:gta", url="u", title="GTA 6", status="done")
        actu = Video(key="news:pace-actu", url="u", title="Actu", status="done")
        s.add_all([gta, actu])
        s.commit()
        for i, (video, v24) in enumerate([(gta, 100), (gta, 300), (actu, 5)]):
            c = Clip(video_id=video.id, group=f"pace{i}", start=0, end=30, title=f"t{i}")
            s.add(c)
            s.commit()
            p = Post(clip_id=c.id, platform="youtube", status="published", published_at=t0 + timedelta(hours=i))
            s.add(p)
            s.commit()
            for age, views in ((3, v24 // 10), (24, v24), (72, v24 * 3)):
                s.add(PostStat(post_id=p.id, fetched_at=p.published_at + timedelta(hours=age), views=views))
        s.commit()
    assert sorted(pace.views_at_age(t0 - timedelta(hours=1), t0 + timedelta(hours=5))) == [100, 300]


def test_next_post_varies_streamers(monkeypatch):
    cfg = worker.get_settings()
    monkeypatch.setattr(cfg, "diverse_last", 2)
    monkeypatch.setattr(cfg, "diverse_min_ratio", 0.7)
    monkeypatch.setattr(worker.gta6, "active", lambda: False)
    monkeypatch.setattr(worker.growth, "queue_boosts", lambda: {})
    plat = "pace_test"  # plateforme à part : la file des autres tests n'interfère pas
    with db.session() as s:
        a = Source(name="StreamA", platform="twitch", url="https://twitch.tv/a")
        b = Source(name="StreamB", platform="twitch", url="https://twitch.tv/b")
        s.add_all([a, b])
        s.commit()
        va = Video(key="pace:a", url="u", title="GTA 6 A", source_id=a.id, status="done")
        vb = Video(key="pace:b", url="u", title="GTA 6 B", source_id=b.id, status="done")
        s.add_all([va, vb])
        s.commit()

        def clip(video, score, status="pending", ago=None):
            c = Clip(video_id=video.id, group=f"pv{video.id}{score}{status}", start=0, end=30, score=score, title="x")
            s.add(c)
            s.commit()
            p = Post(clip_id=c.id, platform=plat, status=status,
                     published_at=now() - timedelta(minutes=ago) if ago else None)
            s.add(p)
            s.commit()
            return p.id

        clip(va, 0.5, "published", ago=90)
        clip(va, 0.5, "published", ago=40)  # les 2 derniers Shorts : StreamA
        best_a = clip(va, 0.9)
        good_b = clip(vb, 0.8)
        assert worker.next_post(s, plat).id == good_b  # StreamB, presque aussi bon, passe devant
        s.get(Post, good_b).status = "cancelled"
        s.commit()
        weak_b = clip(vb, 0.5)
        assert worker.next_post(s, plat).id == best_a  # StreamB trop faible : le meilleur part quand même
        monkeypatch.setattr(cfg, "diverse_last", 0)
        assert worker.next_post(s, plat).id == best_a
        assert weak_b
        for p in s.exec(worker.select(Post).where(Post.platform == plat)).all():  # les pages ne connaissent pas plat
            s.delete(p)
        s.commit()


def test_titles_remembered_for_a_week(monkeypatch):
    monkeypatch.setattr(pace.get_settings(), "title_memory_days", 7)
    with db.session() as s:
        v = Video(key="pace:titles", url="u", title="GTA 6", status="done")
        s.add(v)
        s.commit()
        c = Clip(video_id=v.id, group="pacetitle", start=0, end=30, title="Chowh1 GTA 6 : il vole la dépanneuse",
                 created_at=now() - timedelta(days=5))
        s.add(c)
        s.commit()
        s.add(Post(clip_id=c.id, platform="youtube", status="published", published_at=now() - timedelta(days=5)))
        s.commit()
    recent = engage.recent_titles()
    assert "Chowh1 GTA 6 : il vole la dépanneuse" in recent  # publié il y a 5 jours : toujours évité
    assert engage.too_close("Chowh1 GTA 6 : il vole une dépanneuse", "", recent)


def test_pages_show_pace(monkeypatch):
    from fastapi.testclient import TestClient

    from app.web.main import app, auth

    _pace_on(monkeypatch)
    platforms._put(pace.KEY, json.dumps({"level": 14, "since": now().isoformat(), "ref": 320.0,
                                         "reason": "les vues tiennent", "history": [
                                             {"at": now().isoformat(), "from": 12, "to": 14}]}))
    app.dependency_overrides[auth] = lambda: None
    try:
        client = TestClient(app)
        stats, clips = client.get("/stats"), client.get("/clips")
    finally:
        app.dependency_overrides.pop(auth, None)
        platforms._put(pace.KEY, None)
    assert stats.status_code == 200 and "Rythme de publication" in stats.text and "<b>14 vidéos</b>" in stats.text
    assert "12 → 14" in stats.text and "320 vues" in stats.text
    assert clips.status_code == 200 and "Au plus 14 vidéos par jour" in clips.text and "rythme auto" in clips.text


def test_force_16_for_3_days_then_auto_resumes(monkeypatch):
    cfg = _pace_on(monkeypatch)
    monkeypatch.setattr(worker.gta6, "active", lambda: False)
    monkeypatch.setattr(platforms, "daily_limit", lambda p: 10)  # limite de l'interface plus basse : le forçage prime
    monkeypatch.setattr(cfg, "max_posts_per_day", 100)
    monkeypatch.setattr(pace, "reference", lambda at=None: 300.0)
    platforms._put(pace.KEY, json.dumps({"level": 8, "since": (now() - timedelta(days=3)).isoformat(), "ref": 594.0,
                                         "reason": "vues en chute", "history": []}))
    assert worker.post_limit("youtube") == 8  # rythme auto freiné

    f = pace.force(16, days=3)
    assert f["level"] == 16 and 71.9 < (f["until"] - now()).total_seconds() / 3600 < 72.1
    assert pace.level() == 16 and worker.post_limit("youtube") == 16 and worker.daily_cap() == 16
    assert pace.status()["forced"] == 16 and pace.status()["forced_until"]

    # pendant le forçage : aucun frein, même si les vues s'effondrent
    monkeypatch.setattr(pace, "views_at_age", lambda a, b: [5] * 12)
    st = pace.update(now() + timedelta(hours=60))
    assert pace.level() == 16 and not st.get("changed") and pace.state()["level"] == 8 and not sent
    assert "forcé à 16" in st["reason"]

    # forçage terminé : retour au rythme auto, au niveau d'avant, avec une notification
    later = now() + timedelta(hours=73)
    st = pace.update(later)
    assert pace.forced(later) is None and pace.forced() is None  # forçage retiré à la fin
    assert sent and "Fin du forçage" in sent[-1] and "8/jour" in sent[-1]
    assert platforms._get(pace.FORCE_KEY) is None and pace.level() == 8
    assert worker.post_limit("youtube") == 8
    assert datetime_from(pace.state()["since"]) >= f["until"] - timedelta(minutes=1)  # ne juge que l'après-forçage

    # arrêt à la main
    pace.force(16, days=1)
    assert pace.level() == 16
    pace.unforce()
    assert pace.level() == 8 and pace.forced() is None
    pace.force(500, days=1)
    assert pace.level() == pace.FORCE_MAX  # borné
    pace.unforce()
    platforms._put(pace.KEY, None)


def datetime_from(iso):
    from datetime import datetime
    return datetime.fromisoformat(iso)


def test_force_form_on_stats(monkeypatch):
    from fastapi.testclient import TestClient

    from app.web.main import app, auth

    _pace_on(monkeypatch)
    app.dependency_overrides[auth] = lambda: None
    try:
        client = TestClient(app)
        r = client.post("/pace", data={"action": "force", "level": "16", "days": "3"}, follow_redirects=False)
        assert r.status_code == 303 and pace.forced()["level"] == 16
        page = client.get("/stats").text
        assert "Forcé à 16 vidéos par jour jusqu'au" in page and "Reprendre le rythme auto" in page
        assert "forcé jusqu'au" in client.get("/clips").text
        client.post("/pace", data={"action": "auto"}, follow_redirects=False)
        assert pace.forced() is None
        assert client.post("/pace", data={"action": "x"}).status_code == 400
    finally:
        app.dependency_overrides.pop(auth, None)
        pace.unforce()
        platforms._put(pace.KEY, None)
