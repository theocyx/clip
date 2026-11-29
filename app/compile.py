"""« Vidéo de la semaine » : compilation longue 16:9 « TOP 15 des moments les plus fous de GTA 6 ».

Pourquoi : les Shorts ne comptent pas dans les 4000 heures de visionnage exigées pour la monétisation, seules les
vidéos longues comptent. Une ou deux fois par semaine (COMPIL_PER_WEEK, réglable sur la page Statistiques ;
mercredi et dimanche par défaut), les meilleurs Shorts sont remontés en une vidéo de ~11 min :

- sélection : vues corrigées de l'âge (un Short d'hier n'a pas fini sa course), rétention, interactions, abonnés
  gagnés ; 3 moments au plus par streamer (variété) ; jamais deux fois le même Short ;
- ouverture : 3 flashs des meilleurs moments + voix off (« reste jusqu'au numéro 1 ») puis carte titre animée ;
- compte à rebours du moins bon au meilleur (on reste jusqu'au bout), carte « #7 » animée avant chaque moment
  (flash, bande de couleur, chiffre qui claque, whoosh, voix off « Numéro 7, Untel »), « LE PODIUM »,
  « LE NUMÉRO 1 », relance au milieu (« le meilleur arrive ») ;
- autour du Short : rang aux couleurs du podium, photo et pseudo du streamer, titre du moment, points du compte
  à rebours ;
- carte de fin : préféré en commentaire, abonnement, prochain TOP, merci aux streamers ;
- son : voix off au-dessus du jeu (le jeu baisse quand elle parle), musique sous l'ouverture et la fin, niveau
  identique d'un moment à l'autre (-14 LUFS) ;
- titre SEO (plusieurs formules essayées, la meilleure gardée selon les vues), chapitres, crédits, miniature
  « TOP 15 » dessinée, montage l'après-midi et mise en ligne le soir (COMPIL_PUBLISH_HOUR).

Les vidéos longues sont rangées sous la plateforme « youtube_long » : elles ne prennent pas de place dans le quota
de Shorts du jour et ne faussent pas l'apprentissage des Shorts."""
from __future__ import annotations

import json
import logging
import math
import random
import re
import shutil
import statistics
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

from sqlmodel import col, select

from . import compile_art as art
from . import db, growth, notify, platforms
from .config import get_settings
from .models import Clip, ClipInfo, Post, PostStat, Source, Video, now
from .pipeline import media

log = logging.getLogger(__name__)

PREFIX = "compil:"
ON_KEY, NOW_KEY, FREQ_KEY, MSG_KEY = "compil_on", "compil_now", "compil_per_week", "compil_msg"
W, H = art.W, art.H
FG_W = art.FG_W
SIDE = art.SIDE
TRIES = 3
FRAME0_SKIP = 0.05  # 1re image du Short = sa miniature (THUMB_FIRST_FRAME) : coupée dans la compilation
COLD_FLASHES = 3
COLD_SECONDS = 2.3
INTRO_MIN = 10.5  # YouTube : chaque chapitre doit durer au moins 10 s, « Intro » comprise
TITLE_MIN = 3.0
BUMPER_SECONDS = 1.3
BUMPER_LONG = 2.0  # « LE PODIUM », « LE NUMÉRO 1 »
OUTRO_SECONDS = 10.0
MUSIC_GAIN = 0.2
SFX_GAIN = 0.3
DAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
_busy = threading.Lock()


# ---------- réglages ----------

def enabled() -> bool:
    v = platforms._get(ON_KEY)
    return get_settings().compil if v is None else v == "1"


def set_enabled(on: bool) -> None:
    platforms._put(ON_KEY, "1" if on else "0")


def per_week() -> int:
    """1 ou 2 vidéos de la semaine (bouton de la page Statistiques, sinon COMPIL_PER_WEEK)."""
    v = platforms._get(FREQ_KEY)
    try:
        n = int(v) if v is not None else int(get_settings().compil_per_week)
    except ValueError:
        n = int(get_settings().compil_per_week)
    return 2 if n >= 2 else 1


def set_per_week(n: int) -> None:
    platforms._put(FREQ_KEY, "2" if n >= 2 else "1")


def weekdays() -> list[int]:
    cfg = get_settings()
    days = {cfg.compil_day % 7}
    if per_week() >= 2:
        days.add(cfg.compil_day2 % 7)
    return sorted(days)


def kinds() -> list[str]:
    """La vidéo de la semaine ne parle que de GTA (demande du 29/11) : ni actus, ni histoires, ni autre jeu."""
    cfg = get_settings()
    if cfg.compil_gta_only:
        return ["clip"]
    return [k.strip() for k in (cfg.compil_kinds or "").split(",") if k.strip() in growth.KINDS
            and k.strip() != "compil"]


# autres jeux nommés dans le titre d'un moment : il n'a rien à faire dans un TOP GTA
OTHER_GAMES = re.compile(
    r"\b(fortnite|minecraft|valorant|league of legends|rocket league|fifa|ea ?fc|call of duty|warzone|apex|"
    r"overwatch|fall guys|among us|tft|teamfight|elden ring|zelda|pok[eé]mon|roblox|counter[- ]strike|cs ?go|"
    r"cs ?2|dayz|red dead|rdr ?2|cyberpunk|sims ?4|lethal company|clash royale|brawl stars|hearthstone|"
    r"dofus|wow|world of warcraft|diablo|dead by daylight|tarkov|palworld|geoguessr|just chatting|marvel rivals)\b",
    re.I)


def gta6_released() -> datetime | None:
    """Début de la sortie de GTA 6 (GTA6_DATE, heure de Paris, moins GTA6_HOURS_BEFORE), en UTC comme la base :
    avant, les « moments GTA » ne sont que de l'attente (subathons, actus, autres jeux en attendant)."""
    cfg = get_settings()
    try:
        d = datetime.fromisoformat(cfg.gta6_date).replace(tzinfo=ZoneInfo(cfg.timezone))
    except (ValueError, TypeError):
        return None
    return (d - timedelta(hours=cfg.gta6_hours_before)).astimezone(timezone.utc).replace(tzinfo=None)


def is_gta(video_title: str, clip_title: str, info: dict) -> bool:
    """Moment GTA : GTA nommé dans le live ou le moment, et aucun autre jeu nommé dans le titre du moment ;
    un live qui annonce un autre jeu ne compte que si le moment lui-même parle de GTA."""
    from .pipeline import engage

    own = f"{clip_title} {info.get('hook', '')}"
    if OTHER_GAMES.search(own):
        return False
    said = f"{own} {info.get('text', '')}"
    if OTHER_GAMES.search(video_title or "") and not engage.topic("", said):
        return False
    return bool(engage.topic(video_title or "", said))


def request_now(kind: str = "") -> None:
    """Bouton « Monter maintenant » : une compilation de plus (démarrée dans les 15 s), mise en ligne dès
    qu'elle est prête, même si ce n'est pas le jour. Elle ne prend pas la place de celles du mercredi/dimanche."""
    note(None)
    platforms._put(NOW_KEY, kind or (kinds() or ["clip"])[0])


def note(text: str | None) -> None:
    """Message affiché sur la page Statistiques (pourquoi « Monter maintenant » n'a rien donné…)."""
    platforms._put(MSG_KEY, json.dumps({"at": now().isoformat(), "text": text}, ensure_ascii=False) if text else None)


def last_note() -> str:
    try:
        data = json.loads(platforms._get(MSG_KEY) or "{}")
        if data and now() - datetime.fromisoformat(data["at"]) < timedelta(days=1):
            return data["text"]
    except (ValueError, KeyError, TypeError):
        pass
    return ""


def _local(at: datetime | None = None) -> datetime:
    tz = ZoneInfo(get_settings().timezone)
    return at.astimezone(tz) if at else datetime.now(tz)


def week_key(kind: str, at: datetime | None = None) -> str:
    """Clé du créneau du jour : « compil:clip:2026-W48 » le jour principal (dimanche), « …-W48-d2 » le 2e jour."""
    t = _local(at)
    y, w, _ = t.isocalendar()
    base = f"{PREFIX}{kind}:{y}-W{w:02d}"
    return base if t.weekday() == get_settings().compil_day % 7 else f"{base}-d{t.weekday()}"


def manual_key(kind: str, at: datetime | None = None) -> str:
    t = _local(at)
    y, w, _ = t.isocalendar()
    return f"{PREFIX}{kind}:{y}-W{w:02d}-m{t:%u%H%M%S}"


def exists(key: str) -> bool:
    with db.session() as s:
        return s.exec(select(Video.id).where(Video.key == key)).first() is not None


def due(kind: str, at: datetime | None = None) -> bool:
    cfg = get_settings()
    t = _local(at)
    if not enabled() or t.weekday() not in weekdays() or t.hour < cfg.compil_hour:
        return False
    key = week_key(kind, at)
    return not exists(key) and platforms._get("compil_skip:" + key) is None


def next_slot(at: datetime | None = None) -> datetime:
    """Prochaine vidéo de la semaine après aujourd'hui (annoncée dans la carte de fin et la description)."""
    cfg = get_settings()
    t = _local(at)
    for k in range(1, 8):
        d = t + timedelta(days=k)
        if d.weekday() in weekdays():
            return d.replace(hour=cfg.compil_publish_hour % 24, minute=0, second=0, microsecond=0)
    return t + timedelta(days=7)


def next_label(at: datetime | None = None) -> str:
    t, d = _local(at), next_slot(at)
    day = DAYS[d.weekday()]
    return f"{day} prochain" if (d.date() - t.date()).days >= 7 else day


def publish_time(at: datetime | None = None) -> datetime:
    """Mise en ligne le soir du jour du créneau (COMPIL_PUBLISH_HOUR), tout de suite si l'heure est passée.
    En UTC sans fuseau, comme le reste de la base."""
    t = _local(at)
    when = t.replace(hour=get_settings().compil_publish_hour % 24, minute=0, second=0, microsecond=0)
    return when.astimezone(timezone.utc).replace(tzinfo=None)


# ---------- choix des Shorts ----------

def used_clips(kind: str) -> set[int]:
    """Shorts déjà mis dans une compilation de ce type (jamais deux fois)."""
    out: set[int] = set()
    with db.session() as s:
        for info in s.exec(select(ClipInfo).join(Clip, Clip.id == ClipInfo.clip_id).join(
                Video, Video.id == Clip.video_id).where(col(Video.key).startswith(PREFIX + kind + ":"))).all():
            try:
                out.update(json.loads(info.data).get("items") or [])
            except ValueError:
                pass
    return out


def _rank01(vals: list[float]) -> list[float]:
    """Rang de chaque valeur ramené entre 0 (la plus faible) et 1 (la plus forte), ex æquo à égalité."""
    n = len(vals)
    if n < 2:
        return [0.5] * n
    order_ = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order_[j + 1]] == vals[order_[i]]:
            j += 1
        r = (i + j) / 2 / (n - 1)
        for k in range(i, j + 1):
            ranks[order_[k]] = r
        i = j + 1
    return ranks


def age_boost(age_h: float) -> float:
    """Un Short fait l'essentiel de ses vues en 48 h : celui d'hier n'a pas fini sa course."""
    return math.sqrt(48 / min(48.0, max(6.0, age_h)))


def rate(items: list[dict]) -> None:
    """Note 0-1 (x["rank"]) : vues corrigées de l'âge (55 %), rétention (20 %), interactions (15 %), note IA du
    moment (10 %). Une mesure absente pour presque tous les Shorts ne compte pas ; absente pour un seul, il prend
    la moyenne."""
    from . import learning

    if not items:
        return
    comps: list[tuple[float, list[float | None]]] = [
        (0.55, [math.log1p(x["views"] * age_boost(x.get("age_h", 48))) for x in items]),
        (0.2, [x["stat"].avg_view_pct if x.get("stat") is not None and x["stat"].avg_view_pct is not None
               else None for x in items]),
        (0.15, [learning.interaction_rate(x["stat"]) if x.get("stat") is not None and x["stat"].views >= 20
                else None for x in items]),
        (0.1, [float(x["clip"].score or 0) for x in items]),
    ]
    total = [0.0] * len(items)
    weight = 0.0
    for w, vals in comps:
        known = [v for v in vals if v is not None]
        if len(known) < 3 and len(items) >= 3 or len(set(known)) < 2:
            continue
        r = _rank01(known)
        it = iter(r)
        full = [next(it) if v is not None else 0.5 for v in vals]
        for i, v in enumerate(full):
            total[i] += w * v
        weight += w
    for x, t in zip(items, total):
        x["rank"] = t / weight if weight else 0.5


def candidates(kind: str, days: float) -> list[dict]:
    """Shorts YouTube de ce type publiés depuis `days` jours dont le fichier existe encore, les meilleurs d'abord."""
    since = now() - timedelta(days=days)
    used = used_clips(kind)
    released = gta6_released()
    with db.session() as s:
        rows = s.exec(select(Post, Clip, Video).join(Clip, Clip.id == Post.clip_id).join(
            Video, Video.id == Clip.video_id).where(Post.platform == "youtube", Post.status == "published",
                                                    Post.published_at >= since, Clip.status == "ready")).all()
        ids = [c.id for _, c, _ in rows]
        infos = {i.clip_id: i.data for i in s.exec(select(ClipInfo).where(col(ClipInfo.clip_id).in_(ids))).all()}
        stats: dict[int, PostStat] = {}
        for st in s.exec(select(PostStat).where(col(PostStat.post_id).in_([p.id for p, _, _ in rows]))
                         .order_by(col(PostStat.fetched_at))).all():
            stats[st.post_id] = st
        srcs = {x.id: x for x in s.exec(select(Source)).all()}
    out, seen = [], set()
    for post, clip, video in rows:
        try:
            info = json.loads(infos.get(clip.id) or "{}")
        except ValueError:
            info = {}
        if growth.kind_of(info) != kind or clip.id in used or clip.group in seen:
            continue
        src = srcs.get(video.source_id)
        if kind == "clip" and get_settings().compil_gta_only and not (
                src is not None  # un streamer suivi (pas une vidéo d'actu ou de tuto ajoutée à la main)
                and (released is None or video.created_at >= released)  # du vrai jeu, pas l'attente de la sortie
                and is_gta(video.title, clip.title, info)):
            continue
        if not clip.path or not Path(clip.path).is_file():
            continue
        seen.add(clip.group)
        st = stats.get(post.id)
        out.append({"clip": clip, "video": video, "info": info, "views": st.views if st else 0, "stat": st,
                    "age_h": max(0.0, (now() - post.published_at).total_seconds() / 3600),
                    "streamer": src.name if src else "", "channel": src.url if src else "",
                    "platform": src.platform if src else "", "duration": max(0.0, clip.end - clip.start)})
    rate(out)
    return sorted(out, key=lambda x: (-x["rank"], -x["views"], -x["clip"].score))


def select_items(cands: list[dict]) -> list[dict]:
    """Les meilleurs jusqu'à la durée visée, COMPIL_PER_STREAMER moments au plus par streamer (levé s'il n'y a pas
    assez de Shorts pour une compilation)."""
    cfg = get_settings()
    cap, top = cfg.compil_per_streamer, max(1, cfg.compil_max)
    sel, skipped, per, total = [], [], {}, 0.0
    for x in cands:
        if len(sel) >= top or (cfg.compil_target_seconds > 0 and total >= cfg.compil_target_seconds):
            break
        who = (x["streamer"] or "").strip().lower()
        if cap > 0 and who and per.get(who, 0) >= cap:
            skipped.append(x)
            continue
        sel.append(x)
        per[who] = per.get(who, 0) + 1
        total += x["duration"]
    for x in skipped:  # pas assez de variété pour une compilation : on complète avec les meilleurs écartés
        if len(sel) >= top or (len(sel) >= cfg.compil_min and total >= cfg.compil_min_seconds):
            break
        sel.append(x)
        total += x["duration"]
    return sel


def pick(kind: str) -> list[dict]:
    """Les meilleurs Shorts de la semaine (la quinzaine si la semaine ne suffit pas), ou [] si trop peu."""
    cfg = get_settings()
    for days in (cfg.compil_days, 2 * cfg.compil_days):
        cands = candidates(kind, days)[:max(1, cfg.compil_max) * 3]
        for x in cands:  # durée réelle du fichier (blancs coupés)
            try:
                x["duration"] = media.duration(Path(x["clip"].path)) or x["duration"]
            except Exception:
                pass
        for x in cands:
            x["has_wide"] = bool(wide_file(x)) or source_file(x) is not None or can_fetch(x)
        wide = [x for x in cands if x["has_wide"]]
        _shortage.update(wide=len(wide), need=cfg.compil_min)
        # COMPIL_WIDE_ONLY : que des moments en plein écran 16:9, jamais de Short vertical au centre
        sel = select_items(wide if strict_wide(kind) else cands)
        if enough(sel):
            return sel
    return []


_shortage: dict = {}  # moments en 16:9 disponibles au dernier choix (message sur la page Statistiques)


def strict_wide(kind: str) -> bool:
    cfg = get_settings()
    return kind == "clip" and cfg.compil_wide_only and cfg.wide_master


def enough(sel: list[dict]) -> bool:
    cfg = get_settings()
    return len(sel) >= cfg.compil_min and sum(x["duration"] for x in sel) >= cfg.compil_min_seconds


def wide_file(x: dict) -> Path | None:
    """Version 16:9 plein écran du moment, gardée à côté du Short au rendu (WIDE_MASTER)."""
    p = x["info"].get("wide")
    return Path(p) if p and Path(p).is_file() else None


def source_file(x: dict) -> Path | None:
    """Vidéo source du moment, si elle est encore sur le disque (gardée SOURCE_KEEP_DAYS jours)."""
    p = getattr(x["video"], "path", "")
    return Path(p) if p and Path(p).is_file() else None


FETCH_TIMEOUT = 240  # s au plus pour un passage (sinon abandon : le moment est remplacé)
FETCH_BUDGET = 20 * 60  # s au plus de téléchargements par compilation


def can_fetch(x: dict) -> bool:
    """Le passage peut être re-téléchargé (VOD Twitch / vidéo YouTube encore en ligne ; pas un live enregistré,
    ni un passage déjà raté : VOD effacée, réservée aux abonnés…)."""
    v = x["video"]
    return (get_settings().wide_master and bool(getattr(v, "url", "")) and not getattr(v, "is_live", False)
            and "-live:" not in getattr(v, "key", "") and getattr(v, "key", "").split(":")[0] in ("twitch", "youtube")
            and not x["info"].get("wide_fail"))


def stream_urls(url: str) -> list[str]:
    """Adresses directes du flux (une seule pour Twitch, image + son pour YouTube)."""
    from .pipeline import sources

    r = _run(["yt-dlp", "-g", "--no-warnings", "-f", sources.FORMAT, url], timeout=90)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "").strip()[-300:] or "yt-dlp -g a échoué")
    urls = [u for u in r.stdout.split() if "://" in u]
    if not urls:
        raise RuntimeError("aucun flux")
    return urls[:2]


def _http_get(url: str, timeout: float = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def hls_parts(url: str, a: float, b: float, depth: int = 0) -> tuple[list[str], str | None, float]:
    """Segments d'une VOD HLS (Twitch) qui couvrent [a, b], segment d'init fMP4 éventuel, et l'instant où commence
    le 1er segment gardé. On ne lit que la liste : aucun segment avant le passage n'est téléchargé."""
    text = _http_get(url).decode("utf-8", "replace")
    lines = [ln.strip() for ln in text.splitlines()]
    if "#EXT-X-STREAM-INF" in text and depth < 2:  # liste des qualités : la première (la meilleure)
        for ln in lines:
            if ln and not ln.startswith("#"):
                return hls_parts(urllib.parse.urljoin(url, ln), a, b, depth + 1)
    t, d, init, picked, first = 0.0, None, None, [], None
    for ln in lines:
        if ln.startswith("#EXT-X-MAP:"):
            m = re.search(r'URI="([^"]+)"', ln)
            init = urllib.parse.urljoin(url, m.group(1)) if m else None
        elif ln.startswith("#EXTINF:"):
            d = float(ln[8:].split(",")[0])
        elif ln and not ln.startswith("#") and d is not None:
            if t + d > a - 0.5 and t < b + 0.5:
                picked.append(urllib.parse.urljoin(url, ln))
                first = t if first is None else first
            t += d
            d = None
            if picked and t > b + 0.5:
                break
    return picked, init, first or 0.0


def fetch_section(x: dict, out_dir: Path) -> Path | None:
    """Télécharge seulement le passage du moment dans la vidéo d'origine (la source est effacée après le rendu).
    VOD Twitch (HLS) : seuls les segments du passage sont récupérés (ffmpeg -ss relisait toute la VOD depuis le
    début) ; YouTube : ffmpeg se place directement au bon endroit. FETCH_TIMEOUT s au plus, fichier vérifié.
    None si raté (le moment est alors remplacé)."""
    if not can_fetch(x):
        return None
    clip = x["clip"]
    dur = clip.end - clip.start
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "section.mp4"
    out.unlink(missing_ok=True)
    deadline = time.monotonic() + FETCH_TIMEOUT
    try:
        urls = stream_urls(x["video"].url)
        enc = ["-t", f"{dur:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(out)]
        if ".m3u8" in urls[0].split("?")[0]:
            parts, init, first = hls_parts(urls[0], clip.start, clip.end)
            if not parts or len(parts) > 60:
                raise RuntimeError(f"passage introuvable dans la VOD ({len(parts)} segments)")
            joined = out_dir / ("joined.mp4" if init else "joined.ts")
            with open(joined, "wb") as f:
                for u in ([init] if init else []) + parts:
                    left = deadline - time.monotonic()
                    if left <= 5:
                        raise RuntimeError("trop lent")
                    f.write(_http_get(u, timeout=min(30, left)))
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, clip.start - first):.3f}", "-i", str(joined),
                   "-map", "0:v:0", "-map", "0:a:0?", *enc]
        else:
            inputs: list[str] = []
            for u in urls:
                inputs += ["-rw_timeout", "20000000", "-ss", f"{clip.start:.3f}", "-i", u]
            cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-map", "0:v:0", "-map", f"{len(urls) - 1}:a:0?", *enc]
        r = _run(cmd, timeout=max(10.0, deadline - time.monotonic()))
        if r.returncode != 0:
            raise RuntimeError((r.stderr or "").strip()[-300:] or "ffmpeg a échoué")
        got = media.duration(out) if out.is_file() and out.stat().st_size > 20_000 else 0
        if not got or got < 0.8 * dur:
            raise RuntimeError(f"passage incomplet ({got or 0:.0f} s sur {dur:.0f} s)")
        return out
    except (subprocess.TimeoutExpired, OSError, ValueError, RuntimeError) as e:
        log.warning("Passage de « %s » non téléchargé : %s", clip.title, e)
        out.unlink(missing_ok=True)
        return None


def mark_wide_fail(x: dict) -> None:
    """Passage impossible à re-télécharger : on ne le retente plus (ni dans ce montage, ni dans les suivants)."""
    x["info"]["wide_fail"] = now().isoformat()
    with db.session() as s:
        row = s.get(ClipInfo, x["clip"].id)
        data = json.loads(row.data) if row else {}
        data["wide_fail"] = x["info"]["wide_fail"]
        s.merge(ClipInfo(clip_id=x["clip"].id, data=json.dumps(data, ensure_ascii=False)))
        s.commit()


def ensure_wide(x: dict, work: Path | None = None) -> Path | None:
    """Version 16:9 du moment : celle du rendu, sinon découpée dans la source si elle est encore là, sinon dans le
    passage re-téléchargé (Shorts rendus avant la version 16:9). None si impossible : le Short servira."""
    have = wide_file(x)
    cfg = get_settings()
    if have or x.get("wide_tried") or not cfg.wide_master or not x["clip"].path:
        return have
    x["wide_tried"] = True  # une seule tentative par montage
    from .pipeline import render as prender, subtitles

    clip = x["clip"]
    pieces = [(clip.start, clip.end)]
    src, cut = source_file(x), pieces
    tmp = None
    if src is None:
        if not can_fetch(x) or not budget_left(x):
            return None
        tmp = (work or Path(clip.path).parent) / f"section_{clip.id}"
        started = time.monotonic()
        src = fetch_section(x, tmp)
        _spent[0] += time.monotonic() - started
        cut = [(0.0, clip.end - clip.start)]
        if src is None:
            shutil.rmtree(tmp, ignore_errors=True)
            mark_wide_fail(x)
            return None
    ass = ""
    try:
        if cfg.wide_subtitles:
            tj = cfg.videos_dir / str(x["video"].id) / "transcript.json"
            data = json.loads(tj.read_text()) if tj.is_file() else []
            segs = data if isinstance(data, list) else data.get("segments", [])
            ass = subtitles.build_wide_ass(segs, pieces, cfg.font_name) if segs else ""
    except Exception:
        ass = ""
    out = Path(clip.path).with_name(Path(clip.path).stem + "_wide.mp4")
    try:
        prender.render_wide(src, cut, ass, out)
    except Exception as e:
        log.warning("Version 16:9 de « %s » impossible : %s", clip.title, e)
        return None
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    peak = x["info"].get("peak")
    extra = {"wide": str(out),
             "wide_peak": float(peak) - clip.start if peak is not None and clip.start <= peak <= clip.end else None}
    x["info"].update(extra)
    with db.session() as s:
        row = s.get(ClipInfo, clip.id)
        data = json.loads(row.data) if row else {}
        data.update(extra)
        s.merge(ClipInfo(clip_id=clip.id, data=json.dumps(data, ensure_ascii=False)))
        s.commit()
    return out


_spent = [0.0]  # secondes de téléchargement de passages dans le montage en cours


def budget_left(x: dict) -> bool:
    if _spent[0] < FETCH_BUDGET:
        return True
    log.info("Compilation : plus de temps pour re-télécharger « %s » (le moment est remplacé)", x["clip"].title)
    return False


def widen(kind: str, sel: list[dict], work: Path, progress: Callable[[float], None] | None = None) -> list[dict]:
    """Prépare la version 16:9 de chaque moment choisi (une seule tentative chacun) ; renvoie ceux qui l'ont."""
    for k, x in enumerate(sel):
        x["has_wide"] = ensure_wide(x, work) is not None
        if progress:
            progress(100 * (k + 1) / len(sel))
    return [x for x in sel if x["has_wide"]]


def wide_selection(kind: str, sel: list[dict], work: Path,
                   progress: Callable[[float], None] | None = None) -> list[dict]:
    """Moments choisis, chacun avec sa version 16:9. Un moment dont le passage n'a pas pu être re-téléchargé est
    remplacé par le suivant au classement (3 tours au plus). COMPIL_WIDE_ONLY : [] s'il n'en reste pas assez
    (pas de vidéo plutôt qu'une vidéo de Shorts verticaux au centre)."""
    if kind != "clip" or not get_settings().wide_master:
        return sel
    _spent[0] = 0.0
    best: list[dict] = []
    for _ in range(3):
        wide = widen(kind, sel, work, progress)
        if len(wide) == len(sel) or not strict_wide(kind):
            return sel
        best = wide
        again = pick(kind)  # les passages ratés ne comptent plus parmi les moments en 16:9
        if not again or {x["clip"].id for x in again} == {x["clip"].id for x in sel}:
            break
        tried = {x["clip"].id: x for x in sel}
        sel = [tried.get(x["clip"].id, x) for x in again]
    if len(best) < len(sel):
        log.info("Compilation : %d moment(s) sans version 16:9 retiré(s)", len(sel) - len(best))
    return best if enough(best) else []


def order(kind: str, sel: list[dict]) -> list[dict]:
    """Clips GTA : compte à rebours, le meilleur à la fin (on reste jusqu'au bout), mais on ouvre sur un moment
    fort (le 4e meilleur) plutôt que sur le plus faible, et jamais deux fois le même streamer à la suite.
    Sinon le meilleur d'abord."""
    best_first = sorted(sel, key=lambda x: (-x.get("rank", 0), -x["views"], -x["clip"].score))
    if kind != "clip":
        return best_first
    seq = ([best_first[3]] + best_first[4:][::-1] + best_first[:3][::-1]) if len(best_first) >= 6 \
        else best_first[::-1]
    return spread(seq)


def spread(seq: list[dict]) -> list[dict]:
    """Évite deux moments du même streamer à la suite (le podium, les 3 derniers, ne bouge pas)."""
    out = list(seq)
    n = len(out)
    fixed = max(0, n - 3)

    def who(k: int) -> str:
        return (out[k].get("streamer") or "").lower() if 0 <= k < n else ""

    for i in range(1, n):
        if not who(i) or who(i) != who(i - 1):
            continue
        if i < fixed:  # on fait venir un autre streamer plus loin à cette place
            for j in range(i + 1, fixed):
                if who(j) != who(i - 1) and who(i) not in (who(j - 1) if j - 1 != i else "", who(j + 1)):
                    out[i], out[j] = out[j], out[i]
                    break
        elif i - 1 < fixed:  # juste avant le podium : on échange avec un moment plus tôt
            for k in range(i - 2, -1, -1):
                if who(k) != who(i) and who(i - 1) not in (who(k - 1), who(k + 1)):
                    out[i - 1], out[k] = out[k], out[i - 1]
                    break
    return out


# ---------- textes ----------

def stamp(t: float) -> str:
    t = int(t)
    h, m, s = t // 3600, t % 3600 // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def clean_title(title: str) -> str:
    from .pipeline.hook import strip_emojis

    t = re.sub(r"\s*#\w+", "", strip_emojis(title or ""))
    return re.sub(r"\s{2,}", " ", t).strip(" -–:")


_TITLE_PREFIX = re.compile(r"^\s*(?:[\w'’.\-]+(?:\s+[\w'’.\-]+){0,2}\s+)?gta\s*(?:6|vi)?\s*[:\-–|]\s*", re.I)


def tidy_title(title: str) -> str:
    """Titre du Short sans le préfixe « Untel GTA 6 : » / « GTA 6 - » ni hashtag ni emoji."""
    t = _TITLE_PREFIX.sub("", clean_title(title))
    t = t.strip(" .,:;-–")
    return (t[:1].upper() + t[1:]) if t else clean_title(title)


def captions(items: list[dict]) -> None:
    """x["caption"] : légende « sujet + action » écrite par l'IA locale d'après ce qui est dit, sinon le titre du
    Short nettoyé (les titres bruts tirés de la transcription se lisaient mal : « 97, on n'aurait plus mieux
    faire »). L'IA est abandonnée après 2 échecs (occupée ou absente)."""
    from .pipeline import llm

    fails = 0
    for x in items:
        base = tidy_title(x["info"].get("polished_title") or x["clip"].title)
        cap = ""
        if get_settings().compil_captions and fails < 2:
            cap = llm.caption(x["info"].get("text", ""), base)
            fails = 0 if cap else fails + 1
        x["caption"] = cap or base


def label(kind: str, i: int, n: int) -> str:
    return f"#{n - i}" if kind == "clip" else f"{i + 1}/{n}"


def rank_of(kind: str, i: int, n: int) -> int:
    return n - i if kind == "clip" else i + 1


def short_hook(x: dict, max_len: int = 46) -> str:
    """Accroche courte du moment (titre d'ouverture du Short, sinon son titre), sans emoji ni guillemets."""
    raw = clean_title(x["info"].get("hook") or x["clip"].title).replace("«", "").replace("»", "").replace('"', "")
    raw = re.sub(r"\s{2,}", " ", raw).strip(" .,:;-")
    if raw.isupper() and len(raw) > 6:  # titre tout en majuscules : illisible dans un titre YouTube
        raw = raw[:1] + raw[1:].lower()
    if len(raw) > max_len:
        raw = raw[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:-") + "…"
    return raw


def speakable(name: str) -> str:
    """Pseudo lisible par la voix off (« Mister_V » → « Mister V »)."""
    return re.sub(r"\s{2,}", " ", re.sub(r"[_\-.|]+", " ", name or "")).strip()


def live_hours(days: float) -> float:
    """Heures de lives / vidéos sources traitées sur la période (« 120 h de lives regardées »)."""
    since = now() - timedelta(days=days)
    with db.session() as s:
        durs = s.exec(select(Video.duration).where(Video.source_id != None, Video.status == "done",  # noqa: E711
                                                   Video.created_at >= since)).all()
    return sum(d or 0 for d in durs) / 3600


TITLE_STYLES = ("top", "gta", "hook", "hours")


def title_styles(items: list[dict], hours: float) -> list[str]:
    out = ["top", "gta"]
    if items and short_hook(max(items, key=lambda x: x.get("rank", 0))):
        out.append("hook")
    if hours >= 10:
        out.append("hours")
    return out


def title_history() -> dict[str, dict]:
    """{formule de titre: {"uses": n, "views": [vues des compilations mesurées (3 jours et plus)]}}."""
    from . import learning

    with db.session() as s:
        rows = s.exec(select(Post, ClipInfo).join(ClipInfo, ClipInfo.clip_id == Post.clip_id).where(
            Post.platform == growth.LONG, Post.status == "published")).all()
        infos = [(p, json.loads(i.data or "{}")) for p, i in rows]
    last = learning.latest_stats([p.id for p, _ in infos])
    out: dict[str, dict] = {}
    for p, info in infos:
        name = info.get("title_style")
        if not name:
            continue
        h = out.setdefault(name, {"uses": 0, "views": []})
        h["uses"] += 1
        if p.published_at and now() - p.published_at >= timedelta(days=3) and p.id in last:
            h["views"].append(last[p.id].views)
    with db.session() as s:  # montées mais pas encore en ligne : comptent dans la rotation
        for info in s.exec(select(ClipInfo).join(Clip, Clip.id == ClipInfo.clip_id).join(
                Video, Video.id == Clip.video_id).where(col(Video.key).startswith(PREFIX),
                                                        Video.status == "compil_ready")).all():
            name = json.loads(info.data or "{}").get("title_style")
            if name:
                out.setdefault(name, {"uses": 0, "views": []})["uses"] += 1
    return out


def choose_title_style(available: list[str], rng: random.Random | None = None) -> str:
    """Chaque formule est d'abord essayée une fois ; ensuite la meilleure (vues médianes) est gardée, avec une
    autre essayée une fois sur quatre (les goûts du public changent)."""
    rng = rng or random.Random()
    hist = title_history()
    uses = {k: hist.get(k, {}).get("uses", 0) for k in available}
    untried = [k for k in available if uses[k] == 0]
    if untried:
        return untried[0]
    measured = {k: hist[k]["views"] for k in available if hist.get(k, {}).get("views")}
    if len(measured) < len(available):  # pas encore mesurée partout : la moins mesurée
        return min(available, key=lambda k: (len(measured.get(k, [])), uses[k]))
    best = max(available, key=lambda k: statistics.median(measured[k]))
    others = [k for k in available if k != best]
    if others and rng.random() < 0.25:
        return min(others, key=lambda k: (len(measured[k]), uses[k]))
    return best


def clip_title(style_name: str, items: list[dict], names: list[str], hours: float) -> str:
    n = len(items)
    best = max(items, key=lambda x: x.get("rank", 0)) if items else None
    base = {
        "top": f"TOP {n} des moments les plus FOUS de GTA 6 cette semaine",
        "gta": f"GTA 6 : les {n} moments les plus fous de la semaine",
        "hook": f"{short_hook(best) if best else ''}… et {n - 1} autres moments FOUS sur GTA 6",
        "hours": f"{round(hours)} h de lives GTA 6 en une semaine : les {n} meilleurs moments",
    }.get(style_name) or f"TOP {n} des moments les plus FOUS de GTA 6 cette semaine"
    base = base.replace("…… ", "… ")
    for k in (3, 2, 1):
        if len(names) >= k:
            cand = f"{base} ({', '.join(names[:k])}{'…' if len(names) > k else ''})"
            if len(cand) <= 100:
                return cand
    return base[:100]


def texts(kind: str, items: list[dict], starts: list[float], at: datetime | None = None, intro: float = 0.0,
          style_name: str = "top", hours: float = 0.0) -> tuple[str, str, list[str]]:
    """(titre, description avec chapitres, tags) de la compilation."""
    from . import interact

    n = len(items)
    monday = (_local(at) - timedelta(days=_local(at).weekday())).strftime("%d/%m")
    best = sorted(items, key=lambda x: (-x.get("rank", 0), -x["views"]))
    names = list(dict.fromkeys(x["streamer"] for x in best if x["streamer"]))
    if kind == "clip":
        title = clip_title(style_name, items, names, hours)
        who = f" : {', '.join(names[:6])}" if names else ""
        intro_txt = (f"Les {n} moments les plus fous, drôles et incroyables de GTA 6 cette semaine chez les "
                     f"streamers FR{who}. Compte à rebours du #{n} au #1 : reste jusqu'au bout.\n"
                     f"C'est lequel ton préféré ? Donne juste le numéro en commentaire 👇")
        tags = ["GTA6", "GTA6FR", "GTARP", "GTA", "GTAVI", "Twitch", "TOP"]
        extra_tags = ["GTA 6", "GTA 6 FR", "GTA 6 meilleurs moments", "GTA 6 moments drôles", "GTA RP FR",
                      "top GTA 6", "best of GTA 6", "streamers FR"] + names[:10]
    elif kind == "story":
        subj = clean_title(best[0]["clip"].title)[:50]
        title = f"{n} histoires vraies troublantes : {subj} et d'autres"
        intro_txt = f"{n} histoires vraies à écouter d'une traite. Laquelle t'a le plus marqué ? Dis-le en commentaire 👇"
        tags = ["histoire", "histoirevraie", "mystère", "faitdivers"]
        extra_tags = ["histoires vraies", "histoire vraie", "mystère", "compilation"]
    else:
        title = f"L'actu de la semaine en {n} vidéos (semaine du {monday})"
        intro_txt = f"Les {n} infos de la semaine du {monday}, résumées en 1 minute chacune."
        tags = ["actu", "actualité", "info", "news"]
        extra_tags = ["actualité de la semaine", "résumé de l'actu", "info"]
    lines = [intro_txt, ""]
    extra = [x for x in (interact.share_line("compil" if kind == "clip" else kind), growth.subscribe_line(kind)) if x]
    if extra:
        lines += extra + [""]
    lines.append("Chapitres :")
    if intro > 0 and (not starts or starts[0] >= 10):
        lines.append("0:00 Intro")
    for i, (x, t0) in enumerate(zip(items, starts)):
        name = x.get("caption") or clean_title(x["clip"].title)
        low = name.lower()
        who = f"{x['streamer']} : " if kind == "clip" and x["streamer"] and x["streamer"].lower() not in low \
            and speakable(x["streamer"]).lower() not in low else ""
        t0 = 0.0 if i == 0 and not (intro > 0 and t0 >= 10) else t0
        lines.append(f"{stamp(t0)} {x.get('label') or label(kind, i, n)} {who}{name}"[:120])
    if kind == "clip" and names:
        lines += ["", "🎮 Streamers (allez les soutenir) :"]
        for name in names:
            url = next((x["channel"] for x in items if x["streamer"] == name and x["channel"]), "")
            lines.append(f"• {name} : {url}" if url else f"• {name}")
    if kind == "clip":
        days = " et ".join(DAYS[d] for d in weekdays())
        lines += ["", f"🔔 Nouveau TOP chaque {days} à {get_settings().compil_publish_hour % 24} h."]
        if hours >= 1:
            lines.append(f"Les meilleurs moments sélectionnés parmi {round(hours)} h de lives GTA 6 cette semaine.")
    lines += ["", " ".join("#" + t for t in tags[:5])]
    all_tags = list(dict.fromkeys(tags + extra_tags))
    while sum(len(t) + 3 for t in all_tags) > 480:  # limite YouTube : 500 caractères de tags
        all_tags.pop()
    return title[:100], "\n".join(lines)[:4900], all_tags


# ---------- images ----------

def frame(src: Path, at: float, out: Path) -> Path | None:
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, at):.2f}", "-i", str(src), "-frames:v", "1",
                        str(out)], capture_output=True, timeout=120)
    return out if r.returncode == 0 and out.exists() else None


def grab(src: Path, at: float, out: Path):
    from PIL import Image

    p = frame(src, at, out)
    if not p:
        return None
    try:
        return Image.open(p).convert("RGB")
    except Exception:
        return None


def game_and_cam(img, info: dict):
    """Image du jeu et facecam tirées d'une image du Short (jeu en haut / facecam en bas en style magazine,
    facecam en haut en style tiktok), sans le titre ni les sous-titres de la jonction."""
    if img is None:
        return None, None
    cfg = get_settings()
    w, h = img.size
    k = h / 1920
    if info.get("layout") == "split" and h > w:
        if info.get("style") == "magazine":
            cam_h = round(cfg.mag_cam_height * k)
            return img.crop((0, round(110 * k), w, h - cam_h - round(170 * k))), img.crop((0, h - cam_h, w, h))
        cam_h = round(cfg.split_cam_height * k)
        return img.crop((0, cam_h + round(160 * k), w, h - round(200 * k))), img.crop((0, 0, w, cam_h))
    if h > w:
        return img.crop((0, round(160 * k), w, round(1500 * k))), None
    return img, None


def wide_cam(img, box: dict | None):
    """Facecam découpée dans une image 16:9 (cadre en fractions de l'image), un peu élargie ; None sans facecam."""
    if img is None or not box or box.get("w", 0) <= 0 or box.get("h", 0) <= 0:
        return None
    w, h = img.size
    mx, my = box["w"] * 0.08, box["h"] * 0.08
    x0, y0 = max(0.0, box["x"] - mx), max(0.0, box["y"] - my)
    x1, y1 = min(1.0, box["x"] + box["w"] + mx), min(1.0, box["y"] + box["h"] + my)
    if (x1 - x0) * w < 40 or (y1 - y0) * h < 40:
        return None
    return img.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))


def avatar_for(x: dict):
    """Photo Twitch du streamer (en cache), None sinon (initiale sur un dégradé à la place)."""
    from .pipeline import chat, style

    if x.get("platform") != "twitch":
        return None
    try:
        return style.twitch_avatar(chat.twitch_channel(x.get("channel", "")), get_settings().data_dir / "avatars")
    except Exception:
        return None


def make_thumbnail(kind: str, items: list[dict], out: Path) -> Path | None:
    """Miniature 1280x720 : « TOP 15 » en très gros, accroche du n° 1, image du jeu et facecam du n° 1."""
    try:
        best = max(items, key=lambda x: (x.get("rank", 0), x["views"]))
        if best.get("wide"):  # image 16:9 du moment fort, facecam découpée dans le coin où elle est
            off = peak_offset(best)
            at_s = off + 0.3 if off is not None else best["ss"] + best["dur"] * 0.55
            img = grab(best["src"], at_s, out.with_suffix(".frame.png"))
            cam = wide_cam(img, best["info"].get("cam"))
            game = img.crop((0, 0, img.width, round(img.height * 0.82))) if img is not None else None  # sans sous-titres
        else:
            src = Path(best["clip"].path)
            dur = media.duration(src) or best["duration"]
            img = grab(src, best.get("ss", 0.0) + max(0.5, dur * 0.55), out.with_suffix(".frame.png"))
            game, cam = game_and_cam(img, best["info"])
        n = len(items)
        if kind == "clip":
            big, tag, hook = f"TOP {n}", "GTA 6 · LA SEMAINE", short_hook(best, 40)
        elif kind == "story":
            big, tag, hook = f"{n} HISTOIRES", "HISTOIRES VRAIES", short_hook(best, 40)
        else:
            big, tag, hook = f"{n} INFOS", "L'ACTU DE LA SEMAINE", short_hook(best, 40)
        return art.thumbnail(game, cam, big, hook, tag, out)
    except Exception:
        log.exception("Miniature de la compilation impossible")
        return None


# ---------- montage ----------

def has_audio(src: Path) -> bool:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                        "-of", "csv=p=0", str(src)], capture_output=True, text=True, timeout=60)
    return bool(r.stdout.strip())


def segment_cmd(src: Path, png: Path, out: Path, dur: float, audio: bool = True, ss: float = 0.0,
                white_in: bool = False) -> list[str]:
    """Un Short vertical posé au centre d'une image 16:9 (fond : le même clip flouté), habillage par-dessus.
    Fondu du son de 60 ms à chaque bout (pas de « clic » entre deux moments)."""
    vf = ("[0:v]scale=480:270:force_original_aspect_ratio=increase,crop=480:270,boxblur=12:2,"
          f"scale={W}:{H},eq=brightness=-0.12:saturation=1.15,setsar=1[bg];"
          f"[0:v]scale=-2:{H},setsar=1[fg];[bg][fg]overlay=(W-w)/2:0[b];"
          "[b][1:v]overlay=0:0,fps=30" + (",fade=t=in:st=0:d=0.2:color=white" if white_in else "")
          + ",format=yuv420p[v];")
    fade = f"afade=t=in:st=0:d=0.06,afade=t=out:st={max(0.0, dur - 0.08):.3f}:d=0.08"
    vf += (f"[0:a]aresample=48000,aformat=channel_layouts=stereo,{fade}[a]" if audio else
           f"[2:a]atrim=0:{dur:.3f}[a]")
    seek = ["-ss", f"{ss:.3f}"] if ss > 0 else []
    return ["ffmpeg", "-y", "-v", "error", *seek, "-i", str(src), "-i", str(png), "-f", "lavfi", "-t", f"{dur:.3f}",
            "-i", "anullsrc=r=48000:cl=stereo", "-filter_complex", vf, "-map", "[v]", "-map", "[a]",
            "-t", f"{dur:.3f}", *art.VIDEO_ARGS, *art.AUDIO_ARGS, *art.MUX_ARGS, str(out)]


def _nice(cmd: list[str]) -> list[str]:
    """Priorité basse : la compilation ne ralentit pas le traitement des lives (ni ne fait chauffer d'un coup)."""
    return (["nice", "-n", "15"] + cmd) if shutil.which("nice") else cmd


def _run(cmd: list[str], timeout: float = 1800) -> subprocess.CompletedProcess:
    return subprocess.run(_nice(cmd), capture_output=True, text=True, timeout=timeout)


def bumper_sub(kind: str, rank: int, n: int, i: int) -> str:
    if kind != "clip":
        return ""
    if rank == 1:
        return "Le numéro 1"
    if rank == 3 and n >= 5:
        return "Le podium"
    if i == 0:
        return f"Top {n} GTA 6"
    return ""


def is_mid(i: int, n: int) -> bool:
    return n >= 8 and i == n // 2


def tease_for(kind: str, rank: int, n: int, i: int) -> str:
    if kind != "clip":
        return ""
    if is_mid(i, n):
        return "Le n°1 arrive bientôt"
    if rank == 2:
        return "Le n°1 juste après"
    return ""


def bumper_line(kind: str, rank: int, n: int, i: int, streamer: str) -> str:
    """Ce que dit la voix off sur la carte numérotée."""
    if kind == "story":
        return f"Histoire numéro {i + 1}."
    if kind != "clip":
        return ""
    who = speakable(streamer)
    w = f", {who}" if who else ""
    if rank == 1:
        return f"Et le numéro 1 de la semaine{w} !"
    if rank == 3 and n >= 5:
        return f"Le podium ! Numéro 3{w}."
    line = f"Numéro {rank}{w}."
    if is_mid(i, n):
        line += " Reste jusqu'au bout, le meilleur arrive."
    return line


def intro_line(kind: str, n: int) -> str:
    if kind == "clip":
        return (f"Cette semaine sur GTA 6, les streamers ont fait n'importe quoi. Voici le top {n} des moments "
                f"les plus fous… et reste jusqu'au numéro 1.")
    if kind == "story":
        return f"{n} histoires vraies, à écouter d'une traite."
    return f"L'actu de la semaine, en {n} vidéos."


def outro_line(kind: str, n: int, at: datetime | None = None) -> str:
    if kind == "clip":
        return (f"C'était le top {n} GTA 6 de la semaine. C'est lequel ton préféré ? Donne le numéro en "
                f"commentaire, et abonne-toi pour ne pas rater le prochain top, {next_label(at)}.")
    return "Laquelle t'a le plus marqué ? Dis-le en commentaire, et abonne-toi pour la suite."


def voice_synth():
    """Lecteur de la voix off (Edge, voix locale Piper en secours). Remplaçable dans les tests."""
    from .news import tts

    return tts.default_synth("news", voice=get_settings().compil_edge_voice or None)


def narration(lines: list[tuple[float, str]], total: float, out: Path) -> list[tuple[float, float]] | None:
    """Voix off : chaque phrase posée à son instant (jamais deux à la fois) dans une piste de la durée de la vidéo.
    Renvoie [(début, fin)] de chaque phrase, ou None (voix coupée ou impossible : la vidéo sort sans)."""
    import wave

    import numpy as np

    lines = [(t, s) for t, s in lines if s and s.strip()]
    if not get_settings().compil_voice or not lines:
        return None
    try:
        from .news import tts

        synth = voice_synth()
        sr = 24000
        track = np.zeros(int((total + 0.5) * sr), np.float32)
        placed, prev_end = [], 0.0
        for t, text in lines:
            res = synth(text)
            audio, a_sr = np.asarray(res[0], np.float32), int(res[1])
            audio = tts.trim(audio, a_sr)
            if audio.size == 0:
                continue
            if a_sr != sr:
                n_out = int(len(audio) * sr / a_sr)
                audio = np.interp(np.arange(n_out) * a_sr / sr, np.arange(len(audio)), audio).astype(np.float32)
            peak = float(np.abs(audio).max())
            if peak < 1e-4:
                continue
            audio *= 0.9 / peak
            start = max(t, prev_end + 0.15)
            a = int(start * sr)
            if a >= len(track):
                break
            seg = audio[:len(track) - a]
            track[a:a + len(seg)] += seg
            prev_end = start + len(seg) / sr
            placed.append((round(start, 3), round(prev_end, 3)))
        if not placed:
            return None
        pcm = (np.clip(track, -1, 1) * 32767).astype(np.int16)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return placed
    except Exception as e:
        log.warning("Voix off de la compilation impossible (%s) : vidéo sans voix off.", e)
        return None


def pick_music() -> Path | None:
    if not get_settings().compil_music:
        return None
    try:
        from .news import montage

        return montage.pick_music()
    except Exception:
        return None


def mix_cmd(raw: Path, out: Path, total: float, voice: Path | None = None, sfx: Path | None = None,
            music: Path | None = None, windows: list[tuple[float, float]] | None = None,
            loud: bool = True) -> list[str]:
    """Son final : jeu (baissé quand la voix off parle) + voix off + whooshs + musique sous l'ouverture et la fin,
    le tout mis à -14 LUFS (niveau identique d'un moment à l'autre). L'image est recopiée telle quelle."""
    fmt = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
    inputs = ["-i", str(raw)]
    fc = [f"[0:a]{fmt}[main]"]
    mixes: list[str] = []
    main = "[main]"
    idx = 1
    if voice:
        inputs += ["-i", str(voice)]
        fc.append(f"[{idx}:a]{fmt},asplit=2[vk][vm]")
        fc.append("[main][vk]sidechaincompress=threshold=0.02:ratio=8:attack=15:release=450[duck]")
        main = "[duck]"
        mixes.append("[vm]")
        idx += 1
    if sfx:
        inputs += ["-i", str(sfx)]
        fc.append(f"[{idx}:a]{fmt}[sfx]")
        mixes.append("[sfx]")
        idx += 1
    windows = [(a, b) for a, b in (windows or []) if b - a > 1.0]
    if music and windows:
        inputs += ["-stream_loop", "-1", "-i", str(music)]
        fc.append(f"[{idx}:a]{fmt},asplit={len(windows)}" + "".join(f"[mu{k}]" for k in range(len(windows))))
        offset = 0.0
        for k, (a, b) in enumerate(windows):
            d = b - a
            ms = int(a * 1000)
            fc.append(f"[mu{k}]atrim={offset:.3f}:{offset + d:.3f},asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.6,"
                      f"afade=t=out:st={max(0.0, d - 1.2):.3f}:d=1.2,volume={MUSIC_GAIN},adelay={ms}|{ms}[m{k}]")
            mixes.append(f"[m{k}]")
            offset += d  # un autre passage du morceau pour la fin
        idx += 1
    chain = f"{main}{''.join(mixes)}amix=inputs={1 + len(mixes)}:duration=first:normalize=0" if mixes else \
        f"{main}anull"
    if loud:
        chain += ",loudnorm=I=-14:TP=-1.5:LRA=11"
    fc.append(chain + ",aresample=48000[a]")
    return ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(fc), "-map", "0:v", "-map", "[a]",
            "-t", f"{total:.3f}", "-c:v", "copy", *art.AUDIO_ARGS, "-movflags", "+faststart", str(out)]


HEADERS = {"clip": "Top GTA 6 de la semaine", "story": "Histoires vraies", "news": "L'actu de la semaine"}


def peak_offset(x: dict) -> float | None:
    """Instant fort du moment dans sa version 16:9 (pic de son / du chat)."""
    info = x["info"]
    off = info.get("wide_peak")
    if off is None and info.get("peak") is not None and not info.get("cuts"):
        off = float(info["peak"]) - x["clip"].start
    return float(off) if off is not None and 0 <= off <= x["dur_full"] else None


def prepare(kind: str, items: list[dict], work: Path) -> None:
    """Pour chaque moment : version 16:9 plein écran (sinon le Short sans sa 1re image miniature), passage gardé
    (COMPIL_MOMENT_MAX s autour du moment fort), rang, couleur, légende, photo du streamer, fond, coin de la facecam."""
    cfg = get_settings()
    n = len(items)
    if kind == "clip":
        captions(items)
    for i, x in enumerate(items):
        wide = ensure_wide(x, work) if kind == "clip" else None  # déjà tenté : pas de 2e essai
        if wide:
            src, ss0 = wide, 0.0
        else:
            src = Path(x["clip"].path)
            ss0 = FRAME0_SKIP if x["info"].get("thumb_frame0") else 0.0
        full = max(0.5, (media.duration(src) or x["duration"]) - ss0)
        x.update(src=src, wide=bool(wide), dur_full=full)
        ss, dur = ss0, full
        top = cfg.compil_moment_max
        if top > 0 and full > top + 3:  # moment trop long : le passage autour du moment fort
            off = peak_offset(x) if wide else None
            start = min(max(0.0, (off if off is not None else top * 0.45) - top * 0.55), full - top)
            ss, dur = ss0 + start, top
        rank = rank_of(kind, i, n)
        x.update(ss=ss, dur=dur, rank_no=rank, label=label(kind, i, n),
                 accent=art.accent(rank) if kind == "clip" else art.CYCLE[i % len(art.CYCLE)])
        x.setdefault("caption", tidy_title(x["clip"].title))
        x["avatar"] = avatar_for(x) if kind == "clip" else None
        img = grab(src, ss + dur * 0.5, work / f"still_{i}.png")
        x["still"] = img if wide else game_and_cam(img, x["info"])[0]
        cam = x["info"].get("cam") or {}
        cx, cy = cam.get("x", 0) + cam.get("w", 0) / 2, cam.get("y", 0) + cam.get("h", 0) / 2
        # facecam en bas à gauche : bandeau à droite ; facecam en haut à gauche : repère à droite
        x["lower_right"] = bool(cam) and cx < 0.5 and cy > 0.5
        x["corner_right"] = bool(cam) and cx < 0.5 and cy <= 0.5


def hot_start(x: dict) -> float:
    """Instant fort pour les flashs de l'ouverture : le moment fort (version 16:9) ou l'accroche du Short (le
    moment fort montré d'abord), sinon vers 40 % du passage."""
    if x.get("wide"):
        off = peak_offset(x)
        if off is not None and x["ss"] <= off - 0.5 <= x["ss"] + x["dur"] - 1.5:
            return off - 0.5
        return x["ss"] + x["dur"] * 0.4
    if x["info"].get("teaser"):
        return x["ss"] + 0.15
    return x["ss"] + x["dur"] * 0.4


def wide_segment_cmd(src: Path, corner_png: Path, lower_png: Path | None, out: Path, dur: float,
                     audio: bool = True, ss: float = 0.0, white_in: bool = False,
                     lower_until: float = 5.0, from_right: bool = False) -> list[str]:
    """Le moment en plein écran 16:9 (comme dans le live), repère du rang dans un coin tout le long, bandeau
    d'annonce qui glisse du bord où il est posé les `lower_until` premières secondes (sans passer sur la
    facecam). Fondu du son de 60 ms à chaque bout."""
    lu = max(1.0, min(lower_until, dur - 0.6))
    sign = "" if from_right else "-"
    vf = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
          "fps=30[b0];[b0][1:v]overlay=0:0[b1];")
    last = "[b1]"
    if lower_png:
        vf += (f"[b1][2:v]overlay=x='{sign}W*max(0,1-t/0.35){sign or '+'}W*max(0,(t-{lu:.2f})/0.35)':y=0"
               f":enable='lte(t,{lu + 0.4:.2f})'[b2];")
        last = "[b2]"
    vf += f"{last}null" + (",fade=t=in:st=0:d=0.2:color=white" if white_in else "") + ",format=yuv420p[v];"
    fade = f"afade=t=in:st=0:d=0.06,afade=t=out:st={max(0.0, dur - 0.08):.3f}:d=0.08"
    silent = 2 + (1 if lower_png else 0)
    vf += (f"[0:a]aresample=48000,aformat=channel_layouts=stereo,{fade}[a]" if audio else
           f"[{silent}:a]atrim=0:{dur:.3f}[a]")
    seek = ["-ss", f"{ss:.3f}"] if ss > 0 else []
    return ["ffmpeg", "-y", "-v", "error", *seek, "-i", str(src), "-i", str(corner_png),
            *(["-i", str(lower_png)] if lower_png else []), "-f", "lavfi", "-t", f"{dur:.3f}",
            "-i", "anullsrc=r=48000:cl=stereo", "-filter_complex", vf, "-map", "[v]", "-map", "[a]",
            "-t", f"{dur:.3f}", *art.VIDEO_ARGS, *art.AUDIO_ARGS, *art.MUX_ARGS, str(out)]


def render(kind: str, items: list[dict], work: Path, header: str, at: datetime | None = None,
           progress: Callable[[float], None] | None = None) -> tuple[Path, list[float], list[dict], float]:
    """Monte la compilation ; renvoie (fichier, début de chaque moment (sa carte numérotée), moments gardés, durée
    de l'ouverture). Chaque habillage est facultatif : s'il échoue, la vidéo sort sans lui."""
    cfg = get_settings()
    work.mkdir(parents=True, exist_ok=True)
    progress = progress or (lambda p: None)
    n = len(items)
    prepare(kind, items, work)
    parts: list[Path] = []
    t = 0.0
    voice: list[tuple[float, str]] = []
    whoosh: list[float] = []
    booms: list[float] = []
    music: list[tuple[float, float]] = []

    def add(p: Path) -> float:
        nonlocal t
        start = t
        parts.append(p)
        t += media.duration(p)
        return start

    # ouverture : 3 flashs des meilleurs moments puis carte titre
    intro = 0.0
    if cfg.compil_intro and n >= 3:
        try:
            hot = sorted(items, key=lambda x: (x.get("rank", 0), x["views"]))[-COLD_FLASHES:]
            flashes = []
            for j, x in enumerate(hot):
                a = hot_start(x)
                d = max(0.8, min(COLD_SECONDS, x["ss"] + x["dur"] - a - 0.1))
                out = work / f"cold_{j}.mp4"
                if x["wide"]:
                    png = art.corner(work / f"cold_{j}.png", "", x["accent"], 0, 1, text="À voir dans ce top",
                                     right=x["corner_right"])
                    cmd = wide_segment_cmd(x["src"], png, None, out, d, has_audio(x["src"]), ss=a, white_in=True)
                else:
                    png = art.panel(work / f"cold_{j}.png", "Cette semaine", "", x["caption"], x["streamer"],
                                    x["avatar"], x["accent"], 0, 1, tease="À voir dans ce top",
                                    platform=x["platform"])
                    cmd = segment_cmd(x["src"], png, out, d, has_audio(x["src"]), ss=a, white_in=True)
                r = _run(cmd)
                if r.returncode == 0:
                    flashes.append(out)
            cold = sum(media.duration(p) for p in flashes)
            secs = max(TITLE_MIN, INTRO_MIN - cold)
            if kind == "clip":
                big, tag, line = f"TOP {n}", "GTA 6", "Les moments les plus fous de la semaine"
            elif kind == "story":
                big, tag, line = f"{n} HISTOIRES", "Histoires vraies", "À écouter d'une traite"
            else:
                big, tag, line = f"{n} INFOS", "L'actu de la semaine", ""
            seen, faces = set(), []
            for x in reversed(items):  # meilleurs d'abord, un visage par streamer
                if x["streamer"] and x["streamer"] not in seen:
                    seen.add(x["streamer"])
                    faces.append((x["avatar"], x["streamer"]))
            card = art.title_card(big, tag, line, faces, hot[-1]["still"], secs, work / "title.mp4")
            for j, p in enumerate(flashes):
                s0 = add(p)
                if j:
                    whoosh.append(s0)
            s0 = add(card)
            whoosh.append(s0)
            booms.append(s0)
            intro = t
            music.append((0.0, intro))
            voice.append((0.35, intro_line(kind, n)))
        except Exception as e:
            log.warning("Ouverture de la compilation impossible (%s) : sans ouverture.", e)
            parts.clear()
            t, intro, whoosh, booms, music, voice = 0.0, 0.0, [], [], [], []
    progress(10)

    starts, kept = [], []
    for i, x in enumerate(items):
        rank = x["rank_no"]
        seg = work / f"seg_{i:02d}.mp4"
        if x["wide"]:
            top_txt = f"Top {n} GTA 6" if kind == "clip" else header
            tease = tease_for(kind, rank, n, i)
            corner = art.corner(work / f"corner_{i}.png", x["label"], x["accent"], i, n,
                                text=tease or top_txt, right=x["corner_right"])
            lower = art.lower_third(work / f"lower_{i}.png", x["label"], x["caption"], x["streamer"], x["avatar"],
                                    x["accent"], x["platform"], right=x["lower_right"])
            cmd = wide_segment_cmd(x["src"], corner, lower, seg, x["dur"], has_audio(x["src"]), ss=x["ss"],
                                   from_right=x["lower_right"])
        else:
            png = art.panel(work / f"panel_{i}.png", header, x["label"], x["caption"], x["streamer"],
                            x["avatar"], x["accent"], i, n, tease_for(kind, rank, n, i), x["platform"])
            cmd = segment_cmd(x["src"], png, seg, x["dur"], has_audio(x["src"]), ss=x["ss"])
        r = _run(cmd)
        if r.returncode != 0:
            log.warning("Compilation : Short ignoré (%s) : %s", x["clip"].title, r.stderr[-300:])
            continue
        bump = None
        if cfg.compil_bumpers:
            secs = BUMPER_LONG if kind == "clip" and (rank == 1 or (rank == 3 and n >= 5)) else BUMPER_SECONDS
            try:
                bump = art.bumper(x["label"], bumper_sub(kind, rank, n, i), x["streamer"], x["avatar"],
                                  x["still"], x["accent"], secs, work / f"bump_{i:02d}.mp4")
            except Exception as e:
                log.warning("Carte numérotée impossible (%s) : %s", x["label"], e)
        start = t
        if bump:
            add(bump)
            whoosh.append(start)
            if rank == 1 and kind == "clip":
                booms.append(start)
        add(seg)
        voice.append((start + 0.1, bumper_line(kind, rank, n, i, x["streamer"])))
        starts.append(start)
        kept.append(x)
        progress(10 + 75 * (i + 1) / n)
    if not kept:
        raise RuntimeError("aucun Short n'a pu être monté")

    if cfg.compil_outro:
        try:
            names = list(dict.fromkeys(x["streamer"] for x in reversed(kept) if x["streamer"]))
            faces = [(next(x["avatar"] for x in kept if x["streamer"] == nm), nm) for nm in names]
            lines = ["Donne le numéro en commentaire", "Abonne-toi pour ne rien rater",
                     f"Prochain top : {next_label(at)} {cfg.compil_publish_hour % 24} h"] if kind == "clip" else \
                ["Dis-le en commentaire", "Abonne-toi pour la suite"]
            big = "TON PRÉFÉRÉ ?" if kind == "clip" else "LAQUELLE ?"
            card = art.outro(big, lines, faces, kept[-1]["still"], OUTRO_SECONDS, work / "outro.mp4")
            s0 = add(card)
            whoosh.append(s0)
            music.append((s0, t))
            voice.append((s0 + 0.3, outro_line(kind, len(kept), at)))
        except Exception as e:
            log.warning("Carte de fin impossible : %s", e)

    lst = work / "list.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    raw = work / "raw.mp4"
    r = _run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
              "-movflags", "+faststart", str(raw)])
    if r.returncode != 0:
        raise RuntimeError(f"assemblage impossible : {r.stderr[-300:]}")
    progress(88)
    total = media.duration(raw) or t
    final = work / "compilation.mp4"
    mixed = False
    try:
        vpath = work / "voice.wav"
        placed = narration(voice, total, vpath)
        sfx = None
        if whoosh or booms:
            from .news import motion

            sfx = motion.whoosh_track(whoosh, total, work / "sfx.wav", gain=SFX_GAIN, hits=booms)
        cmd = mix_cmd(raw, final, total, vpath if placed else None, sfx, pick_music(), music, cfg.compil_loudnorm)
        r = _run(cmd, timeout=3600)
        mixed = r.returncode == 0 and final.exists()
        if not mixed:
            log.warning("Son de la compilation : mixage impossible (%s), son d'origine gardé.", r.stderr[-300:])
    except Exception as e:
        log.warning("Son de la compilation : mixage impossible (%s), son d'origine gardé.", e)
    if mixed:
        raw.unlink(missing_ok=True)
    else:
        raw.replace(final)
    for p in parts:
        p.unlink(missing_ok=True)
    for p in work.glob("*.wav"):
        p.unlink(missing_ok=True)
    progress(100)
    return final, starts, kept, intro


def _progress(vid: int, pct: float) -> None:
    try:
        with db.session() as s:
            v = s.get(Video, vid)
            if v:
                v.progress = round(min(100.0, max(0.0, pct)), 1)
                v.updated_at = now()
                s.add(v)
                s.commit()
    except Exception:
        pass


def make(kind: str, at: datetime | None = None, manual: bool = False) -> int | None:
    """Monte une compilation pour ce type. Renvoie l'id de la vidéo, ou None (déjà faite, pas assez de Shorts)."""
    key = manual_key(kind, at) if manual else week_key(kind, at)
    if exists(key):
        return None
    sel = pick(kind)
    if not sel and strict_wide(kind):
        return no_wide(kind, key, at, manual)
    if not sel:
        cfg = get_settings()
        log.info("Compilation %s : pas assez de Shorts encore disponibles (il en faut %d, %d s au total)",
                 growth.KINDS[kind], cfg.compil_min, int(cfg.compil_min_seconds))
        if not manual:
            platforms._put("compil_skip:" + key, now().isoformat())
        else:
            note(f"Pas de vidéo montée : pas assez de moments encore libres (il en faut {cfg.compil_min}, "
                 f"{round(cfg.compil_min_seconds / 60)} min au total, pris dans les Shorts des "
                 f"{round(cfg.compil_days * 2)} derniers jours et pas déjà dans une vidéo de la semaine).")
        return None
    with db.session() as s:
        v = Video(key=key, url="", title=f"Compilation {growth.KINDS[kind]}", status="compiling")
        s.add(v)
        s.commit()
        vid = v.id
    work = get_settings().clips_dir / f"compil_{vid}"
    try:
        work.mkdir(parents=True, exist_ok=True)
        chosen = wide_selection(kind, sel, work, progress=lambda p: _progress(vid, 0.3 * p))
        if not chosen:
            shutil.rmtree(work, ignore_errors=True)
            with db.session() as s:
                s.delete(s.get(Video, vid))
                s.commit()
            return no_wide(kind, key, at, manual)
        items = order(kind, chosen)
        path, starts, kept, intro = render(kind, items, work, HEADERS.get(kind, ""), at,
                                           progress=lambda p: _progress(vid, 30 + 0.7 * p))
        hours = live_hours(get_settings().compil_days) if kind == "clip" else 0.0
        style_name = choose_title_style(title_styles(kept, hours)) if kind == "clip" else ""
        title, desc, tags = texts(kind, kept, starts, at, intro=intro, style_name=style_name, hours=hours)
        dur = media.duration(path)
        make_thumbnail(kind, kept, work / "thumb.jpg")
    except Exception as e:
        log.exception("Compilation %s impossible", growth.KINDS[kind])
        if manual:
            note(f"Montage raté : {str(e)[:200]}")
        with db.session() as s:
            v = s.get(Video, vid)
            v.status, v.error = "failed", str(e)[:500]
            s.add(v)
            s.commit()
        return None
    publish_at = now() if manual else max(now(), publish_time(at))
    with db.session() as s:
        v = s.get(Video, vid)
        v.status, v.title, v.path, v.duration, v.error, v.progress = "compil_ready", title, str(path), dur, "", 100
        s.add(v)
        clip = Clip(video_id=vid, group=f"compil-{uuid.uuid4().hex[:8]}", start=0, end=dur, score=0.0, title=title,
                    description=desc, path=str(path), status="ready")
        s.add(clip)
        s.commit()
        s.merge(ClipInfo(clip_id=clip.id, data=json.dumps({
            "kind": "compil", "of": kind, "title": title, "items": [x["clip"].id for x in kept],
            "tags": tags, "duration": dur, "starts": starts, "intro": intro, "title_style": style_name,
            "publish_at": publish_at.isoformat()}, ensure_ascii=False)))
        s.commit()
    log.info("Compilation %s montée : %s (%d Shorts, %s), mise en ligne %s", growth.KINDS[kind], title, len(kept),
             stamp(dur), "dès que possible" if manual else f"à {get_settings().compil_publish_hour % 24} h")
    return vid


def no_wide(kind: str, key: str, at: datetime | None, manual: bool) -> None:
    """Pas assez de moments en plein écran 16:9 : pas de vidéo (les Shorts rendus depuis la refonte du 29/11 ont
    leur version 16:9, il y en aura assez d'ici quelques jours). Le créneau du jour est retenté jusqu'à 22 h."""
    cfg = get_settings()
    have = _shortage.get("wide", 0)
    msg = (f"Pas de vidéo montée : pas encore assez de moments en plein écran 16:9 ({have} disponibles, il en faut "
           f"{cfg.compil_min} et {round(cfg.compil_min_seconds / 60)} min au total). Les Shorts faits depuis la "
           "refonte du 29/11 ont leur version 16:9 : il y en aura assez d'ici quelques jours.")
    log.info("Compilation %s : %s", growth.KINDS[kind], msg)
    note(msg)
    if not manual and _local(at).hour >= 22:
        platforms._put("compil_skip:" + key, now().isoformat())
    return None


def publish(video_id: int) -> bool:
    """Envoie une compilation montée. Connexion expirée / quota : on réessaiera au prochain passage."""
    from .publish import youtube

    cfg = get_settings()
    with db.session() as s:
        v = s.get(Video, video_id)
        clip = s.exec(select(Clip).where(Clip.video_id == video_id)).first()
        info = s.get(ClipInfo, clip.id) if clip else None
    if not v or not clip or not Path(clip.path).is_file():
        return False
    if not platforms.enabled("youtube") or not youtube.configured() or youtube.auth_error():
        return False
    data = json.loads(info.data) if info else {}
    category = "24" if data.get("of") == "story" and cfg.compil_category == "20" else cfg.compil_category
    tries_key = f"compil_tries:{video_id}"
    try:
        remote = youtube.upload(clip.path, clip.title, clip.description, data.get("tags") or [], shorts=False,
                                category=category)
    except (youtube.AuthExpired, youtube.QuotaExceeded) as e:
        log.warning("Compilation en attente (YouTube) : %s", e)
        return False
    except Exception as e:
        tries = int(platforms._get(tries_key) or 0) + 1
        platforms._put(tries_key, str(tries))
        log.exception("Envoi de la compilation échoué (essai %d/%d)", tries, TRIES)
        if tries >= TRIES:
            with db.session() as s:
                v = s.get(Video, video_id)
                v.status, v.error = "failed", f"Envoi YouTube : {str(e)[:400]}"
                s.add(v)
                s.commit()
            notify.error(f"Compilation pas envoyée après {TRIES} essais : {clip.title}", str(e)[:500])
        return False
    platforms._put(tries_key, None)
    thumb = Path(clip.path).with_name("thumb.jpg")
    if thumb.is_file():
        youtube.set_thumbnail(remote, str(thumb))
    with db.session() as s:
        s.add(Post(clip_id=clip.id, platform=growth.LONG, status="published", remote_id=remote, attempts=1,
                   published_at=now()))
        v = s.get(Video, video_id)
        v.status, v.url = "done", f"https://youtu.be/{remote}"
        s.add(v)
        s.commit()
    log.info("Compilation publiée : %s (https://youtu.be/%s)", clip.title, remote)
    if cfg.notify_published:
        notify.send(f"🎬 Vidéo de la semaine publiée (vidéo longue, heures de visionnage) : {clip.title}\n"
                    f"https://youtu.be/{remote}")
    return True


def pending() -> list[int]:
    with db.session() as s:
        return list(s.exec(select(Video.id).where(col(Video.key).startswith(PREFIX),
                                                  Video.status == "compil_ready")).all())


def ready_to_publish(video_id: int) -> bool:
    """Montée l'après-midi, mise en ligne à COMPIL_PUBLISH_HOUR (tout de suite pour « Monter maintenant »)."""
    with db.session() as s:
        clip = s.exec(select(Clip).where(Clip.video_id == video_id)).first()
        info = s.get(ClipInfo, clip.id) if clip else None
    try:
        at = json.loads(info.data).get("publish_at") if info else None
        return not at or datetime.fromisoformat(at) <= now()
    except ValueError:
        return True


def run_once(at: datetime | None = None) -> None:
    if not _busy.acquire(blocking=False):
        return
    try:
        forced = platforms._get(NOW_KEY)
        if forced:
            platforms._put(NOW_KEY, None)
            if forced in growth.KINDS:
                make(forced, at, manual=True)
        for kind in kinds():
            if due(kind, at):
                make(kind, at)
        for vid in pending():
            if ready_to_publish(vid):
                publish(vid)
    finally:
        _busy.release()


def reset_interrupted() -> None:
    """Compilation coupée par un redémarrage : on efface le brouillon, elle sera remontée."""
    with db.session() as s:
        for v in s.exec(select(Video).where(col(Video.key).startswith(PREFIX), Video.status == "compiling")).all():
            shutil.rmtree(get_settings().clips_dir / f"compil_{v.id}", ignore_errors=True)
            s.delete(v)
        s.commit()


def status() -> dict:
    cfg = get_settings()
    with db.session() as s:
        last = s.exec(select(Video).where(col(Video.key).startswith(PREFIX))
                      .order_by(col(Video.created_at).desc()).limit(4)).all()
    days = " et ".join(DAYS[d] for d in weekdays())
    return {"on": enabled(), "per_week": per_week(), "days": days, "requested": bool(platforms._get(NOW_KEY)),
            "busy": any(v.status == "compiling" for v in last), "msg": last_note(),
            "when": f"{days} à {cfg.compil_publish_hour % 24} h", "next": next_slot(_local() - timedelta(days=1)),
            "kinds": [growth.KINDS[k] for k in kinds()], "last": last,
            "target_min": round(cfg.compil_target_seconds / 60), "voice": cfg.compil_voice}


def loop(stop: threading.Event) -> None:
    stop.wait(60)  # laisse le reste démarrer
    while not stop.is_set():
        try:
            run_once()
        except Exception:
            log.exception("Compilations en erreur")
        for _ in range(20):  # un passage toutes les 5 min, mais « Monter maintenant » part dans les 15 s
            if stop.wait(15) or platforms._get(NOW_KEY):
                break
