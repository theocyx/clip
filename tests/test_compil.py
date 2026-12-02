"""Vidéo de la semaine : sélection, 1 ou 2 par semaine, ouverture / cartes / voix off / fin, titres essayés,
chapitres, mise en ligne le soir."""
import json
import random
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from sqlmodel import select

from app import compile as compil, compile_art as art, db
from app.config import get_settings
from app.models import Clip, ClipInfo, Post, PostStat, Source, Video, now
from tests.test_growth import _cleanup, _mp4, _video

PARIS = ZoneInfo("Europe/Paris")


def _settings(monkeypatch, **extra):
    cfg = get_settings()
    base = {"compil": True, "compil_min": 3, "compil_min_seconds": 3, "compil_max": 8, "compil_days": 7,
            "compil_day": 6, "compil_day2": 2, "compil_hour": 15, "compil_publish_hour": 18, "compil_per_week": 2,
            "compil_per_streamer": 3, "compil_target_seconds": 0, "compil_intro": False, "compil_bumpers": False,
            "compil_outro": False, "compil_voice": False, "compil_music": False, "compil_captions": False,
            "compil_wide_only": False}
    for k, v in {**base, **extra}.items():
        monkeypatch.setattr(cfg, k, v)
    return cfg


def _shorts(tmp_path, specs, seconds=2, first=0):
    """specs : [(streamer, vues, infos)] → ids des clips, dans l'ordre."""
    ids = []
    with db.session() as s:
        srcs = {}
        for k, (name, views, info) in enumerate(specs, start=first):
            if name not in srcs:
                src = Source(name=name, platform="twitch", url=f"https://twitch.tv/{name.lower()}")
                s.add(src)
                s.commit()
                srcs[name] = src.id
            v = _video(s, f"compil-t:{k}", source_id=srcs[name])
            c = Clip(video_id=v.id, group=f"cg{k}", start=0, end=seconds, score=1, title=f"Moment {k} de {name}",
                     path=str(_mp4(tmp_path / f"s{k}.mp4", seconds)))
            s.add(c)
            s.commit()
            s.add(ClipInfo(clip_id=c.id, data=json.dumps(info or {})))
            p = Post(clip_id=c.id, platform="youtube", status="published", remote_id=f"y{k}",
                     published_at=now() - timedelta(days=2))
            s.add(p)
            s.commit()
            s.add(PostStat(post_id=p.id, views=views))
            s.commit()
            ids.append(c.id)
    return ids


def test_twice_a_week_slots(monkeypatch):
    _cleanup()
    _settings(monkeypatch)
    wed = datetime(2026, 12, 2, 16, 0, tzinfo=PARIS)
    sun = datetime(2026, 12, 6, 16, 0, tzinfo=PARIS)
    assert compil.per_week() == 2 and compil.weekdays() == [2, 6]
    assert compil.week_key("clip", sun) == "compil:clip:2026-W49"  # même clé qu'avant le 2e jour
    assert compil.week_key("clip", wed) == "compil:clip:2026-W49-d2"
    assert compil.due("clip", wed) and compil.due("clip", sun)
    assert not compil.due("clip", wed.replace(hour=14))  # montée à partir de 15 h
    assert not compil.due("clip", wed + timedelta(days=1))
    assert compil.next_label(wed) == "dimanche" and compil.next_label(sun) == "mercredi"
    compil.set_per_week(1)
    assert compil.weekdays() == [6] and not compil.due("clip", wed) and compil.due("clip", sun)
    assert compil.next_label(sun) == "dimanche prochain"
    # mise en ligne le soir du créneau (18 h de Paris = 17 h UTC en hiver)
    assert compil.publish_time(wed) == datetime(2026, 12, 2, 17, 0)
    _cleanup()


def test_frequency_buttons(monkeypatch):
    _cleanup()
    from fastapi.testclient import TestClient

    from app.web import main, mfa
    _settings(monkeypatch)
    client = TestClient(main.app)
    client.cookies.set(mfa.SESSION_COOKIE, mfa.make_token("session", 3600))
    r = client.post("/compil", data={"action": "freq1"}, follow_redirects=False)
    assert r.status_code in (302, 303) and compil.per_week() == 1
    assert "Passer à 2 par semaine" in client.get("/stats").text
    client.post("/compil", data={"action": "freq2"}, follow_redirects=False)
    assert compil.per_week() == 2
    page = client.get("/stats").text
    assert "2 fois par semaine" in page and "mercredi et dimanche à 18 h" in page and "Passer à 1 par semaine" in page
    # « Monter maintenant » : la page dit que c'est pris en compte, puis pourquoi rien n'a été monté
    client.post("/compil", data={"action": "now"}, follow_redirects=False)
    assert "Vidéo demandée" in client.get("/stats").text
    compil.run_once(datetime(2026, 12, 3, 10, 0, tzinfo=PARIS))  # aucun Short : rien à monter
    page = client.get("/stats").text
    assert "Vidéo demandée" not in page and "Pas de vidéo montée : pas assez de moments" in page
    client.post("/compil", data={"action": "now"}, follow_redirects=False)
    assert "Pas de vidéo montée" not in client.get("/stats").text
    _cleanup()


def test_rate_and_variety(monkeypatch, tmp_path):
    _cleanup()
    cfg = _settings(monkeypatch, compil_per_streamer=2, compil_min=4)
    # Ana a les 3 meilleurs Shorts : 2 au plus, sauf s'il n'y a pas assez de Shorts
    ids = _shorts(tmp_path, [("Ana", 900, {}), ("Ana", 800, {}), ("Ana", 700, {}), ("Bob", 100, {}),
                             ("Cid", 50, {}), ("Dan", 10, {})])
    sel = compil.pick("clip")
    assert [x["clip"].id for x in sel] == [ids[0], ids[1], ids[3], ids[4], ids[5]]
    monkeypatch.setattr(cfg, "compil_min", 6)
    assert len(compil.pick("clip")) == 6  # pas assez de variété : on complète avec les meilleurs écartés
    # un Short d'il y a 8 h n'a pas fini sa course : ses vues comptent plus
    young, old = {"views": 300, "age_h": 8.0}, {"views": 400, "age_h": 72.0}
    assert compil.age_boost(8) > compil.age_boost(72) == 1.0
    items = [{**young, "clip": Clip(id=1, video_id=1, group="a", start=0, end=1, score=1), "stat": None},
             {**old, "clip": Clip(id=2, video_id=1, group="b", start=0, end=1, score=1), "stat": None},
             {"views": 10, "age_h": 72.0, "clip": Clip(id=3, video_id=1, group="c", start=0, end=1, score=1),
              "stat": None}]
    compil.rate(items)
    assert items[0]["rank"] > items[1]["rank"] > items[2]["rank"]
    # rétention et interactions comptent aussi
    st = [PostStat(post_id=1, views=500, likes=50, avg_view_pct=80), PostStat(post_id=2, views=500, likes=1,
                                                                             avg_view_pct=30),
          PostStat(post_id=3, views=500, likes=5, avg_view_pct=50)]
    items = [{"views": 500, "age_h": 72.0, "stat": s, "clip": Clip(id=i, video_id=1, group=str(i), start=0, end=1,
                                                                    score=1)} for i, s in enumerate(st)]
    compil.rate(items)
    assert items[0]["rank"] > items[2]["rank"] > items[1]["rank"]
    _cleanup()


def test_title_styles_rotate_then_keep_the_best(monkeypatch):
    _cleanup()
    assert compil.choose_title_style(["top", "gta"]) == "top"  # jamais essayée : d'abord
    with db.session() as s:
        for k, (name, views) in enumerate([("top", 100), ("top", 120), ("gta", 900)]):
            v = _video(s, f"compil:clip:2026-W4{k}")
            c = Clip(video_id=v.id, group=f"T{k}", start=0, end=600, score=0, title="TOP")
            s.add(c)
            s.commit()
            s.add(ClipInfo(clip_id=c.id, data=json.dumps({"kind": "compil", "title_style": name})))
            p = Post(clip_id=c.id, platform="youtube_long", status="published", remote_id=f"L{k}",
                     published_at=now() - timedelta(days=5))
            s.add(p)
            s.commit()
            s.add(PostStat(post_id=p.id, views=views))
            s.commit()
    assert compil.choose_title_style(["top", "gta", "hook"]) == "hook"
    rng = random.Random(1)
    picks = [compil.choose_title_style(["top", "gta"], rng) for _ in range(40)]
    assert picks.count("gta") > 20 and "top" in picks  # la meilleure, et l'autre retentée de temps en temps
    items = [{"clip": Clip(id=1, video_id=1, group="a", start=0, end=1, title="Il vole un AVION 😱 #GTA6"),
              "info": {"hook": "IL VOLE UN AVION EN PLEIN BRAQUAGE"}, "rank": 1.0, "views": 1}] * 12
    assert compil.clip_title("hook", items, ["Ana"], 0) == \
        "Il vole un avion en plein braquage… et 11 autres moments FOUS sur GTA 6 (Ana)"
    assert compil.clip_title("hours", items, [], 131.6).startswith("132 h de lives GTA 6 en une semaine")
    assert len(compil.clip_title("top", items, ["Un très long pseudo"] * 9, 0)) <= 100
    _cleanup()


def _fake_voice():
    said = []

    def synth(text, rate=1.0, pitch=0):
        said.append(text)
        sr = 22050
        t = np.arange(int(0.4 * sr)) / sr
        return (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), sr

    synth.said = said
    return synth


def test_weekly_video_full_show(monkeypatch, tmp_path):
    """Ouverture (flashs + carte titre), cartes numérotées, voix off, musique, fin, chapitres, miniature."""
    _cleanup()
    _settings(monkeypatch, compil_intro=True, compil_bumpers=True, compil_outro=True, compil_voice=True,
              compil_music=True)
    monkeypatch.setattr(compil, "INTRO_MIN", 3.0)
    monkeypatch.setattr(compil, "TITLE_MIN", 1.0)
    monkeypatch.setattr(compil, "COLD_SECONDS", 0.6)
    monkeypatch.setattr(compil, "BUMPER_SECONDS", 0.5)
    monkeypatch.setattr(compil, "BUMPER_LONG", 0.6)
    monkeypatch.setattr(compil, "OUTRO_SECONDS", 1.5)
    synth = _fake_voice()
    monkeypatch.setattr(compil, "voice_synth", lambda: synth)
    music = tmp_path / "music.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=330:duration=3", str(music)],
                   check=True)
    monkeypatch.setattr(compil, "pick_music", lambda: music)
    monkeypatch.setattr(art.style, "twitch_avatar", lambda *a, **k: None)
    ids = _shorts(tmp_path, [("Ana", 50, {"thumb_frame0": True}), ("Bob", 500, {"teaser": True}),
                             ("Cid", 200, {}), ("Ana", 10, {})], seconds=3)
    at = datetime(2026, 12, 2, 16, 0, tzinfo=PARIS)
    monkeypatch.setattr(compil, "now", lambda: datetime(2026, 12, 2, 15, 0))  # montée avant 18 h, quel que soit le jour
    vid = compil.make("clip", at)
    assert vid
    with db.session() as s:
        video = s.get(Video, vid)
        clip = s.exec(select(Clip).where(Clip.video_id == vid)).first()
        info = json.loads(s.get(ClipInfo, clip.id).data)
    assert video.key == "compil:clip:2026-W49-d2" and video.status == "compil_ready" and video.progress == 100
    assert info["items"] == [ids[3], ids[0], ids[2], ids[1]]  # compte à rebours, le meilleur à la fin
    assert info["intro"] >= 3.0 and info["starts"][0] == info["intro"]
    # 4 moments (~3 s, le 1er sans sa 1re image) + 4 cartes + ouverture + fin
    assert video.duration > 11.9 + 0.5 * 3 + 0.6 + info["intro"] + 1.4
    assert info["title_style"] == "top" and info["publish_at"] == "2026-12-02T17:00:00"
    assert synth.said[0].startswith("Cette semaine sur GTA 6") and "Numéro 4, Ana." in synth.said
    assert synth.said[1:5] == ["Numéro 4, Ana.", "Numéro 3, Ana.", "Numéro 2, Cid.", "Et le numéro 1 de la semaine, Bob !"]
    assert "prochain top, dimanche" in synth.said[-1]
    assert "0:00 #4 Moment 3 de Ana" in clip.description  # ouverture < 10 s : pas de chapitre « Intro »
    assert "#1 Moment 1 de Bob" in clip.description and "mercredi et dimanche à 18 h" in clip.description
    assert Path(video.path).with_name("thumb.jpg").is_file()
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                            video.path], capture_output=True, text=True).stdout.split()
    assert probe == ["video", "audio"] or sorted(probe) == ["audio", "video"]
    assert not list(Path(video.path).parent.glob("*.wav")) and not list(Path(video.path).parent.glob("seg_*"))
    # mise en ligne le soir seulement ; « Monter maintenant » part dès qu'elle est prête
    monkeypatch.setattr(compil, "now", lambda: datetime(2026, 12, 2, 15, 0))
    assert not compil.ready_to_publish(vid)
    monkeypatch.setattr(compil, "now", lambda: datetime(2026, 12, 2, 17, 1))
    assert compil.ready_to_publish(vid)
    _cleanup()


def test_chapters_and_tags():
    items = [{"clip": Clip(id=i, video_id=1, group=str(i), start=0, end=1, title=f"Moment {i}"),
              "info": {}, "views": 10 * i, "rank": i / 10, "streamer": n, "channel": "", "label": f"#{3 - i}"}
             for i, n in enumerate(["Mister_V", "Ana", "Bob"])]
    items[0]["clip"].title = "Mister V vole une voiture"
    title, desc, tags = compil.texts("clip", items, [11.0, 60.0, 120.0], intro=11.0, style_name="gta", hours=42)
    lines = desc.splitlines()
    i = lines.index("Chapitres :")
    assert lines[i + 1] == "0:00 Intro" and lines[i + 2] == "0:11 #3 Mister V vole une voiture"
    assert lines[i + 4] == "2:00 #1 Bob : Moment 2"
    assert title.startswith("GTA 6 : les 3 moments les plus fous de la semaine (Bob, Ana, Mister_V)")
    assert "42 h de lives" in desc and sum(len(t) + 3 for t in tags) <= 480 and "Bob" in tags


def test_mix_falls_back_to_original_sound(monkeypatch, tmp_path):
    """Si le mixage échoue (ffmpeg trop ancien…), la vidéo garde le son d'origine."""
    _cleanup()
    _settings(monkeypatch)
    _shorts(tmp_path, [("Ana", 30, {}), ("Bob", 20, {}), ("Cid", 10, {})])
    monkeypatch.setattr(compil, "mix_cmd", lambda *a, **k: ["ffmpeg", "-v", "error", "-i", "/nonexistent"])
    vid = compil.make("clip", datetime(2026, 12, 6, 16, 0, tzinfo=PARIS), manual=True)
    with db.session() as s:
        video = s.get(Video, vid)
    assert video.status == "compil_ready" and 5.5 < video.duration < 6.5 and Path(video.path).is_file()
    assert compil.ready_to_publish(vid)  # manuelle : en ligne dès que possible
    assert compil.make("clip", datetime(2026, 12, 6, 16, 0, tzinfo=PARIS), manual=True) is None  # Shorts déjà pris
    _cleanup()


def test_art_cards(tmp_path):
    from PIL import Image

    still = Image.new("RGB", (1080, 1000), (40, 90, 160))
    out = art.bumper("#12", "Le podium", "Ana", None, still, art.accent(3), 0.4, tmp_path / "b.mp4")
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(out)], capture_output=True, text=True).stdout)
    assert 0.3 < dur < 0.6
    png = art.panel(tmp_path / "p.png", "Top GTA 6", "#7", "Il vole un AVION en plein braquage", "Ana", None,
                    art.accent(7), 3, 15, tease="Le n°1 arrive bientôt", platform="twitch")
    assert Image.open(png).size == (1920, 1080)
    thumb = art.thumbnail(still, still.crop((0, 0, 400, 300)), "TOP 15", "Il vole un AVION", "GTA 6",
                          tmp_path / "t.jpg")
    assert Image.open(thumb).size == (1280, 720)
    assert art.accent(1) == art.GOLD and art.accent(2) == art.SILVER and art.accent(3) == art.BRONZE


def test_gta_only(monkeypatch, tmp_path):
    """Que des moments GTA : ni actus, ni histoires, ni autre jeu (demande du 29/11)."""
    _cleanup()
    cfg = _settings(monkeypatch, compil_min=1, compil_min_seconds=1)
    monkeypatch.setattr(cfg, "compil_kinds", "clip,news,story")
    assert compil.kinds() == ["clip"]
    assert compil.is_gta("GTA 6 RP", "Il vole un avion", {})
    assert compil.is_gta("Soirée chill", "Il braque la banque de Vice City", {"text": "on est sur GTA 6 là"})
    assert not compil.is_gta("GTA 6 RP", "Top 1 sur Fortnite", {})
    assert not compil.is_gta("Valorant puis GTA RP", "Ace incroyable", {"text": "le clutch"})
    assert not compil.is_gta("Just Chatting", "Il réagit à une vidéo", {})
    ids = _shorts(tmp_path, [("Ana", 900, {}), ("Bob", 800, {})])
    with db.session() as s:
        s.get(Clip, ids[0]).title = "Il gagne sur Minecraft"
        s.add(s.get(Clip, ids[0]))
        s.commit()
    assert [x["clip"].id for x in compil.candidates("clip", 7)] == [ids[1]]
    # vidéo d'actu / de tuto sans streamer suivi, et moments d'avant la sortie (attente, subathon) : écartés
    more = _shorts(tmp_path, [("Cid", 700, {}), ("Dan", 600, {})], first=10)
    with db.session() as s:
        v = s.get(Video, s.get(Clip, more[0]).video_id)
        v.source_id, v.title = None, "12 réglages PS5 à activer avant GTA 6"
        s.add(v)
        v = s.get(Video, s.get(Clip, more[1]).video_id)
        v.created_at = datetime(2026, 11, 16, 20, 0)
        s.add(v)
        s.commit()
    assert compil.gta6_released() == datetime(2026, 11, 18, 17, 0)  # 19/11 minuit à Paris moins 6 h
    assert [x["clip"].id for x in compil.candidates("clip", 7)] == [ids[1]]
    _cleanup()


# ---------- refonte plein écran 16:9 (après la vidéo 9dCtksSESjI, jugée « à refaire complètement ») ----------

def _wide_mp4(path, seconds=3):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=640x360:rate=30:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=f=330:sample_rate=48000:duration={seconds}", "-c:a", "aac",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-shortest", str(path)],
                   check=True)
    return path


def _size(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()
    return tuple(int(v) for v in out.split(","))


def test_weekly_video_full_screen(monkeypatch, tmp_path):
    """Chaque moment en plein écran 16:9 (plus de Short vertical au centre), repère du rang dans un coin, bandeau
    avec la légende de l'IA à l'opposé de la facecam ; les moments sans version 16:9 sont retirés."""
    _cleanup()
    _settings(monkeypatch, compil_intro=True, compil_bumpers=True, compil_outro=True, compil_captions=True,
              compil_wide_only=True)
    for k, v in {"INTRO_MIN": 3.0, "TITLE_MIN": 1.0, "COLD_SECONDS": 0.6, "BUMPER_SECONDS": 0.5, "BUMPER_LONG": 0.6,
                 "OUTRO_SECONDS": 1.5}.items():
        monkeypatch.setattr(compil, k, v)
    monkeypatch.setattr(art.style, "twitch_avatar", lambda *a, **k: None)
    from app.pipeline import llm
    monkeypatch.setattr(llm, "caption", lambda text, title, timeout=180: f"Il vole un avion ({title[-6:]})")
    lowers, corners = [], []
    real_lower, real_corner = art.lower_third, art.corner
    monkeypatch.setattr(art, "lower_third", lambda *a, **k: lowers.append((a, k)) or real_lower(*a, **k))
    monkeypatch.setattr(art, "corner", lambda *a, **k: corners.append((a, k)) or real_corner(*a, **k))
    cam_left_low = {"x": 0.02, "y": 0.62, "w": 0.24, "h": 0.34}
    specs = []
    for k, (name, views) in enumerate([("Ana", 50), ("Bob", 500), ("Cid", 200), ("Dan", 90), ("Eve", 5)]):
        info = {} if name == "Eve" else {"wide": str(_wide_mp4(tmp_path / f"w{k}.mp4")), "cam": cam_left_low,
                                          "wide_peak": 1.5}
        specs.append((name, views, info))
    ids = _shorts(tmp_path, specs, seconds=3)
    vid = compil.make("clip", datetime(2026, 12, 2, 16, 0, tzinfo=PARIS))
    with db.session() as s:
        video = s.get(Video, vid)
        clip = s.exec(select(Clip).where(Clip.video_id == vid)).first()
        info = json.loads(s.get(ClipInfo, clip.id).data)
    assert video.status == "compil_ready" and _size(video.path) == (1920, 1080)
    assert ids[4] not in info["items"] and len(info["items"]) == 4  # Eve n'a pas de version 16:9 : retirée
    assert len(lowers) == 4 and all(k["right"] for _, k in lowers)  # facecam en bas à gauche : bandeau à droite
    assert {a[2] for a, _ in lowers} == {f"Il vole un avion (de {n})" for n in ("Ana", "Bob", "Cid", "Dan")}
    assert any(k.get("text") == "À voir dans ce top" for _, k in corners)  # flashs de l'ouverture en 16:9 aussi
    assert "#1 Il vole un avion (de Bob)" in clip.description  # légendes dans les chapitres
    assert Path(video.path).with_name("thumb.jpg").is_file()
    _cleanup()


def test_moment_cut_around_the_peak(monkeypatch, tmp_path):
    """Moment trop long : COMPIL_MOMENT_MAX secondes autour du moment fort, qui sert aussi aux flashs d'ouverture."""
    _cleanup()
    _settings(monkeypatch, compil_moment_max=4, compil_min=2, compil_wide_only=True)
    monkeypatch.setattr(art.style, "twitch_avatar", lambda *a, **k: None)
    _shorts(tmp_path, [("Ana", 50, {"wide": str(_wide_mp4(tmp_path / "w.mp4", 10)), "wide_peak": 8.0}),
                       ("Bob", 40, {"wide": str(_wide_mp4(tmp_path / "v.mp4", 6))})], seconds=3)
    sel = compil.pick("clip")
    compil.prepare("clip", sel, tmp_path / "work")
    ana, bob = sel
    assert ana["wide"] and abs(ana["dur"] - 4) < 0.01 and abs(ana["ss"] - (8.0 - 4 * 0.55)) < 0.05
    assert ana["ss"] <= compil.hot_start(ana) == 7.5
    assert bob["wide"] and abs(bob["dur"] - 6) < 0.2 and bob["ss"] == 0.0  # 6 s < 4 + 3 : gardé en entier
    _cleanup()


def test_order_opens_strong_without_repeats():
    """Ouverture sur le 4e meilleur (pas le plus faible), podium à la fin, jamais deux fois le même streamer."""
    names = ["Ana", "Bob", "Cid", "Ana", "Ana", "Bob", "Dan", "Dan", "Eve"]
    sel = [{"clip": Clip(id=i, video_id=1, group=str(i), start=0, end=1, score=1), "views": 100 - i,
            "rank": 1 - i / 10, "streamer": n} for i, n in enumerate(names)]
    out = compil.order("clip", sel)
    ids = [x["clip"].id for x in out]
    assert ids[0] == 3 and ids[-3:] == [2, 1, 0] and sorted(ids) == list(range(9))
    who = [x["streamer"] for x in out]
    assert all(a != b for a, b in zip(who, who[1:])), who


def test_wide_master_and_old_shorts(monkeypatch, tmp_path):
    """Version 16:9 rendue (sous-titres en bas), et pour un Short d'avant la refonte : le passage re-téléchargé."""
    from app.pipeline import render, subtitles

    src = _wide_mp4(tmp_path / "src.mp4", 4)
    segs = [{"start": 0.5, "end": 2.5, "text": "il vole un avion", "words": [
        {"word": " il", "start": 0.5, "end": 0.8}, {"word": " vole", "start": 0.8, "end": 1.2},
        {"word": " un", "start": 1.2, "end": 1.4}, {"word": " avion", "start": 1.4, "end": 2.0}]}]
    ass = subtitles.build_wide_ass(segs, [(0.5, 3.5)], "Montserrat")
    assert "PlayResX: 1920" in ass and "AVION" in ass.upper()
    out = render.render_wide(src, [(0.5, 3.5)], ass, tmp_path / "s_wide.mp4")
    assert _size(out) == (1920, 1080) and 2.8 < compil.media.duration(out) < 3.3
    _cleanup()
    cfg = _settings(monkeypatch)
    with db.session() as s:
        v = Video(key="twitch:123", url="https://www.twitch.tv/videos/123", title="GTA 6 RP", status="done")
        s.add(v)
        s.commit()
        c = Clip(video_id=v.id, group="old", start=100.0, end=103.0, score=1, title="Il vole un avion",
                 path=str(_mp4(tmp_path / "old.mp4", 3)))
        s.add(c)
        s.commit()
        s.add(ClipInfo(clip_id=c.id, data=json.dumps({"peak": 101.5})))
        s.commit()
        tj = cfg.videos_dir / str(v.id) / "transcript.json"
        tj.parent.mkdir(parents=True, exist_ok=True)
        tj.write_text(json.dumps([{**seg, "start": seg["start"] + 100, "end": seg["end"] + 100,
                                   "words": [{**w, "start": w["start"] + 100, "end": w["end"] + 100}
                                             for w in seg["words"]]} for seg in segs]))
        x = {"clip": c, "video": v, "info": {"peak": 101.5}}
    got = []
    monkeypatch.setattr(compil, "fetch_section", lambda x, d: got.append(d) or _wide_mp4(tmp_path / "sec.mp4", 3))
    assert compil.can_fetch(x)
    wide = compil.ensure_wide(x, tmp_path / "work")
    assert wide and wide.name == "old_wide.mp4" and _size(wide) == (1920, 1080) and got
    with db.session() as s:
        data = json.loads(s.get(ClipInfo, c.id).data)
    assert data["wide"] == str(wide) and data["wide_peak"] == 1.5
    live = {"clip": c, "video": Video(key="twitch-live:9", url="https://twitch.tv/ana", is_live=True), "info": {}}
    assert not compil.can_fetch(live)  # live enregistré : rien à re-télécharger
    _cleanup()


def test_no_video_rather_than_vertical_shorts(monkeypatch, tmp_path):
    """COMPIL_WIDE_ONLY : sans assez de moments en 16:9, pas de vidéo (et la page dit pourquoi) au lieu de
    retomber sur des Shorts verticaux au centre (best of du 29/11 au soir)."""
    _cleanup()
    _settings(monkeypatch, compil_wide_only=True)
    _shorts(tmp_path, [("Ana", 30, {}), ("Bob", 20, {}), ("Cid", 10, {"wide": str(_wide_mp4(tmp_path / "w.mp4"))})])
    assert compil.make("clip", datetime(2026, 12, 6, 16, 0, tzinfo=PARIS), manual=True) is None
    with db.session() as s:
        assert not s.exec(select(Video).where(Video.key.startswith("compil:"))).all()
    assert "pas encore assez de moments en plein écran 16:9 (1 disponibles" in compil.last_note()
    # créneau du jour : retenté plus tard dans la journée, abandonné à 22 h
    assert compil.make("clip", datetime(2026, 12, 6, 16, 0, tzinfo=PARIS)) is None
    assert compil.due("clip", datetime(2026, 12, 6, 17, 0, tzinfo=PARIS))
    compil.make("clip", datetime(2026, 12, 6, 22, 5, tzinfo=PARIS))
    assert not compil.due("clip", datetime(2026, 12, 6, 22, 10, tzinfo=PARIS))
    _cleanup()


def test_failed_section_is_replaced_not_retried(monkeypatch, tmp_path):
    """Passage d'une VOD impossible à re-télécharger : une seule tentative (plus de 2e essai au montage), le
    moment est remplacé par un autre en 16:9, et il n'est plus retenté les fois suivantes."""
    _cleanup()
    _settings(monkeypatch, compil_wide_only=True)
    monkeypatch.setattr(art.style, "twitch_avatar", lambda *a, **k: None)
    ids = _shorts(tmp_path, [("Vod", 900, {})] + [(n, v, {"wide": str(_wide_mp4(tmp_path / f"w{n}.mp4"))})
                                               for n, v in (("Ana", 50), ("Bob", 40), ("Cid", 30))])
    with db.session() as s:
        v = s.get(Video, s.get(Clip, ids[0]).video_id)
        v.key, v.url = "twitch:2944110937", "https://www.twitch.tv/videos/2944110937"
        s.add(v)
        s.commit()
    calls = []
    monkeypatch.setattr(compil, "fetch_section", lambda x, d: calls.append(x["clip"].id))
    vid = compil.make("clip", datetime(2026, 12, 6, 16, 0, tzinfo=PARIS), manual=True)
    with db.session() as s:
        clip = s.exec(select(Clip).where(Clip.video_id == vid)).first()
        info = json.loads(s.get(ClipInfo, clip.id).data)
        failed = json.loads(s.get(ClipInfo, ids[0]).data)
    assert calls == [ids[0]] and sorted(info["items"]) == sorted(ids[1:])
    assert failed.get("wide_fail")
    assert not [x for x in compil.candidates("clip", 7) if compil.can_fetch(x)]  # plus retenté
    _cleanup()


def test_twitch_section_downloads_only_its_segments(monkeypatch, tmp_path):
    """VOD Twitch (HLS) : seuls les segments du passage sont téléchargés (ffmpeg -ss relisait toute la VOD)."""
    import functools
    import http.server
    import threading

    vod = tmp_path / "vod"
    vod.mkdir()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=30",
                    "-f", "lavfi", "-i", "sine=f=330:sample_rate=48000:duration=30", "-c:v", "libx264", "-preset",
                    "ultrafast", "-g", "60", "-c:a", "aac", "-f", "hls", "-hls_time", "2", "-hls_playlist_type", "vod",
                    "-hls_segment_filename", str(vod / "%d.ts"), str(vod / "index-dvr.m3u8")], check=True)
    seen = []

    class H(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            seen.append(self.path)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(H, directory=str(vod)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/index-dvr.m3u8"
    monkeypatch.setattr(compil, "stream_urls", lambda u: [url])
    x = {"clip": Clip(id=1, video_id=1, group="g", start=20.3, end=24.3, title="t"),
         "video": Video(key="twitch:1", url="https://www.twitch.tv/videos/1"), "info": {}}
    _settings(monkeypatch)
    try:
        out = compil.fetch_section(x, tmp_path / "sec")
    finally:
        srv.shutdown()
    assert out and 3.8 < compil.media.duration(out) < 4.3
    segs = sorted(int(p.split("/")[-1].split(" ")[0].split(".")[0]) for p in seen if ".ts" in p)
    assert segs and min(segs) >= 9 and max(segs) <= 12, segs  # 20,3-24,3 s : segments 10 à 12 (± 1)
