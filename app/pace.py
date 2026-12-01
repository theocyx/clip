"""Rythme de publication : plus de Shorts par jour, tant que chaque Short garde ses vues.

Le plafond de Shorts par jour part de PACE_START et bouge tout seul, au plus une fois tous les PACE_STEP_HOURS :
- il monte de PACE_STEP (jusqu'à PACE_MAX) si les clips GTA publiés depuis le dernier changement font au moins
  PACE_KEEP (85 %) des vues de référence, mesurées au même âge (24 h), et si le plafond a vraiment été atteint
  la veille (sinon monter ne changerait rien : pas assez de bons clips ou d'heures d'envoi) ;
- il redescend de PACE_STEP si ces vues tombent sous PACE_DROP (75 %) de la référence ;
- il revient d'un coup au plancher PACE_MIN si elles s'effondrent (< PACE_CRASH, 50 %) : YouTube pousse moins
  la chaîne (trop de Shorts, contenu jugé répétitif), on lève le pied avant que ça dure.
La référence = médiane des vues à 24 h des clips GTA des PACE_REF_DAYS derniers jours, recalculée à chaque
changement (et après une semaine sans changement). Seuls les clips GTA comptent : actus et histoires font
beaucoup moins de vues et fausseraient la comparaison.

Forçage (`force`, bouton sur Stats) : N Shorts par jour jusqu'à une date, sans frein ni hausse automatiques.
À la fin, le rythme auto reprend à son niveau d'avant et ne juge que les Shorts publiés après le forçage.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
from sqlmodel import col, select

from . import db, notify, platforms
from .config import get_settings
from .models import Clip, Post, PostStat, Video, now

log = logging.getLogger(__name__)

KEY = "pace"
FORCE_KEY = "pace_force"  # {"level": 16, "until": iso UTC, "since": iso UTC}
FORCE_MAX = 50
HISTORY = 12  # changements gardés pour l'affichage
REBASE_DAYS = 7  # sans changement depuis une semaine : nouvelle référence (la tendance GTA évolue)


def _clamp(level: int) -> int:
    cfg = get_settings()
    lo, hi = max(1, cfg.pace_min), max(1, cfg.pace_max)
    return max(min(lo, hi), min(max(lo, hi), int(level)))


def state() -> dict:
    """{level, since, ref, reason, history}. Pas encore enregistré : PACE_START, à partir de maintenant."""
    raw = platforms._get(KEY)
    try:
        st = json.loads(raw) if raw else None
    except ValueError:
        st = None
    if not isinstance(st, dict) or "level" not in st:
        st = {"level": get_settings().pace_start, "since": now().isoformat(), "ref": None, "reason": "",
              "history": []}
    st["level"] = _clamp(st["level"])
    return st


def _save(st: dict) -> None:
    platforms._put(KEY, json.dumps(st, ensure_ascii=False))


def _forced_raw() -> dict | None:
    try:
        f = json.loads(platforms._get(FORCE_KEY) or "null")
        if isinstance(f, dict) and int(f.get("level", 0)) > 0:
            return {**f, "level": min(FORCE_MAX, int(f["level"])), "until": datetime.fromisoformat(f["until"])}
    except (ValueError, TypeError, KeyError):
        pass
    return None


def forced(at: datetime | None = None) -> dict | None:
    """Forçage en cours : {"level", "until" (UTC sans fuseau)}, sinon None."""
    f = _forced_raw()
    return f if f and f["until"] > (at or now()) else None


def force(n: int, days: float = 3, until: datetime | None = None) -> dict:
    """Force n Shorts par jour jusqu'à `until` (défaut : dans `days` jours), sans frein automatique."""
    n = max(1, min(FORCE_MAX, int(n)))
    end = until or now() + timedelta(days=max(0.0, float(days)))
    platforms._put(FORCE_KEY, json.dumps({"level": n, "until": end.isoformat(timespec="minutes"),
                                          "since": now().isoformat(timespec="minutes")}))
    log.info("Rythme forcé : %d Shorts/jour jusqu'au %s (UTC)", n, end.isoformat(timespec="minutes"))
    return forced() or {}


def unforce() -> None:
    """Fin du forçage tout de suite : le rythme auto reprend."""
    if platforms._get(FORCE_KEY) is not None:
        platforms._put(FORCE_KEY, None)
        st = state()
        st["since"], st["ref"] = now().isoformat(), None  # ne juge que ce qui est publié à partir de maintenant
        st["reason"] = f"forçage arrêté : retour au rythme auto ({st['level']}/jour)"
        _save(st)


def level() -> int:
    """Shorts max par jour et par plateforme : le forçage s'il y en a un, sinon le rythme auto (PACE=true),
    sinon DAILY_CAP (0 = aucun)."""
    cfg = get_settings()
    f = forced()
    if f:
        return f["level"]
    if not cfg.pace:
        return max(0, cfg.daily_cap)
    return state()["level"]


# ---------- mesures ----------

def views_at_age(start: datetime, end: datetime) -> list[int]:
    """Vues à REVIEW_AGE_HOURS (24 h) des clips GTA publiés sur YouTube entre start et end, assez vieux pour
    être mesurés. Actus, histoires et compilations exclues."""
    from . import growth, learning

    age = get_settings().review_age_hours
    end = min(end, now() - timedelta(hours=age))
    if end <= start:
        return []
    with db.session() as s:
        rows = s.exec(select(Post, Video.key).join(Clip, Clip.id == Post.clip_id).join(Video, Video.id == Clip.video_id)
                      .where(Post.platform == "youtube", Post.status == "published",
                             Post.published_at >= start, Post.published_at < end)).all()
        posts = [p for p, key in rows if growth.kind_of_key(key) == "clip"]
        stats = s.exec(select(PostStat).where(col(PostStat.post_id).in_([p.id for p in posts]))).all()
    by_post: dict[int, list[PostStat]] = {}
    for st in stats:
        by_post.setdefault(st.post_id, []).append(st)
    out = []
    for p in posts:
        snap = learning.snapshot_at_age(p, by_post.get(p.id, []), age)
        if snap is not None:
            out.append(int(snap.views))
    return out


def reference(at: datetime | None = None) -> float | None:
    """Médiane des vues à 24 h des clips GTA des PACE_REF_DAYS derniers jours (None si trop peu de mesures)."""
    cfg = get_settings()
    t = at or now()
    views = views_at_age(t - timedelta(days=cfg.pace_ref_days), t)
    return float(np.median(views)) if len(views) >= cfg.pace_min_n else None


def published_yesterday(at: datetime | None = None) -> int:
    """Shorts YouTube publiés la veille (journée entière, heure locale) : le plafond a-t-il servi ?"""
    tz = ZoneInfo(get_settings().timezone)
    local = (at or now()).replace(tzinfo=ZoneInfo("UTC")).astimezone(tz)
    today = local.replace(hour=0, minute=0, second=0, microsecond=0)
    start = (today - timedelta(days=1)).astimezone(ZoneInfo("UTC")).replace(tzinfo=None)
    end = today.astimezone(ZoneInfo("UTC")).replace(tzinfo=None)
    with db.session() as s:
        return len(s.exec(select(Post.id).where(Post.platform == "youtube", Post.status == "published",
                                                Post.published_at >= start, Post.published_at < end)).all())


# ---------- décision ----------

def decide(lvl: int, med: float, ref: float, used: int) -> tuple[int, str]:
    """(nouveau plafond, raison) d'après la médiane des Shorts depuis le dernier changement et la référence."""
    cfg = get_settings()
    ratio = med / ref if ref > 0 else 1.0
    pct = f"{ratio * 100:.0f} %"
    if ratio < cfg.pace_crash and lvl > cfg.pace_min:
        return _clamp(cfg.pace_min), (f"vues en chute ({med:.0f} vues à 24 h, {pct} de la référence {ref:.0f}) : "
                                      f"retour à {_clamp(cfg.pace_min)} Shorts/jour pour ne pas passer pour du spam")
    if ratio < cfg.pace_drop and lvl > cfg.pace_min:
        new = _clamp(lvl - cfg.pace_step)
        return new, f"vues en baisse ({med:.0f} à 24 h, {pct} de la référence {ref:.0f}) : {new} Shorts/jour"
    if ratio >= cfg.pace_keep and lvl < cfg.pace_max:
        if used < lvl - 1:
            return lvl, (f"les vues tiennent ({pct}) mais le plafond n'a pas été atteint hier ({used}/{lvl}) : "
                         "pas assez de bons clips ou d'heures d'envoi, on ne monte pas")
        new = _clamp(lvl + cfg.pace_step)
        return new, f"les vues tiennent ({med:.0f} à 24 h, {pct} de la référence {ref:.0f}) : {new} Shorts/jour"
    if lvl >= cfg.pace_max and ratio >= cfg.pace_keep:
        return lvl, f"maximum atteint ({lvl}/jour), les vues tiennent ({pct})"
    return lvl, f"on garde {lvl} Shorts/jour (vues à {pct} de la référence)"


def _end_of_force(t: datetime) -> dict | None:
    """Forçage en cours : le rythme auto attend sa fin (il jugera les Shorts publiés après). Forçage terminé :
    on le retire et on prévient. Renvoie l'état si le forçage est encore en cours."""
    f = _forced_raw()
    if not f:
        return None
    st = state()
    if f["until"] > t:
        st["since"], st["ref"] = f["until"].isoformat(), None
        st["reason"] = (f"forcé à {f['level']} Shorts/jour jusqu'au {_local(f['until'])}, sans frein ; "
                        f"le rythme auto ({st['level']}/jour) reprend ensuite")
        _save(st)
        return st
    platforms._put(FORCE_KEY, None)
    st["reason"] = f"fin du forçage à {f['level']}/jour : retour au rythme auto ({st['level']}/jour)"
    _save(st)
    notify.send(f"⏱️ Fin du forçage à {f['level']} Shorts/jour : retour au rythme auto ({st['level']}/jour).")
    return None


def _local(t: datetime) -> str:
    return t.replace(tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo(get_settings().timezone)).strftime("%d/%m %H:%M")


def update(at: datetime | None = None) -> dict:
    """Appelé après chaque relevé de stats. Renvoie l'état (avec "changed" si le plafond a bougé)."""
    cfg = get_settings()
    t = at or now()
    held = _end_of_force(t)
    if held is not None:
        return held
    if not cfg.pace:
        return {}
    st = state()
    first = platforms._get(KEY) is None
    since = datetime.fromisoformat(st["since"])
    if st.get("ref") is None:
        st["ref"] = reference(t)
        if st["ref"] is None:
            st["reason"] = f"pas encore assez de clips mesurés à 24 h ({cfg.pace_min_n} nécessaires)"
            _save(st)
            return st
        if first:
            st["reason"] = f"départ à {st['level']} Shorts/jour (référence : {st['ref']:.0f} vues à 24 h)"
            _save(st)
            return st
    waited = (t - since).total_seconds() / 3600
    if waited < cfg.pace_step_hours:
        st["reason"] = st.get("reason") or f"on mesure le rythme actuel ({st['level']}/jour)"
        _save(st)
        return st
    views = views_at_age(since, t)
    if len(views) < cfg.pace_min_n:
        st["reason"] = (f"{len(views)}/{cfg.pace_min_n} clips mesurés à 24 h depuis le passage à "
                        f"{st['level']}/jour : on attend")
        _save(st)
        return st
    med = float(np.median(views))
    new, reason = decide(st["level"], med, float(st["ref"]), published_yesterday(t))
    st["reason"] = reason
    if new != st["level"]:
        old = st["level"]
        st["history"] = ([{"at": t.isoformat(), "from": old, "to": new, "median": med, "ref": st["ref"],
                           "reason": reason}] + st.get("history", []))[:HISTORY]
        st["level"], st["since"] = new, t.isoformat()
        st["ref"] = reference(t) or med
        st["changed"] = True
        log.info("Rythme : %d → %d Shorts/jour (%s)", old, new, reason)
        notify.send(f"{'📈' if new > old else '📉'} Rythme de publication : {old} → {new} Shorts/jour. {reason[:1].upper()}{reason[1:]}.")
    elif waited >= REBASE_DAYS * 24:  # rien ne bouge depuis une semaine : on repart d'une référence fraîche
        st["since"], st["ref"] = t.isoformat(), reference(t) or med
    _save(st)
    return st


def status() -> dict:
    """Pour l'interface : plafond du jour, bornes, dernière raison, derniers changements (heure locale)."""
    cfg = get_settings()
    f = forced()
    force_info = {"forced": f["level"] if f else None, "forced_until": _local(f["until"]) if f else ""}
    if not cfg.pace:
        return {"on": False, "level": max(0, cfg.daily_cap), **force_info}
    st = state()

    def local(iso: str) -> str:
        return _local(datetime.fromisoformat(iso))

    return {"on": True, "level": st["level"], "min": cfg.pace_min, "max": cfg.pace_max, "ref": st.get("ref"),
            "reason": st.get("reason", ""), "since": local(st["since"]),
            "history": [{**h, "at": local(h["at"])} for h in st.get("history", [])], **force_info}
