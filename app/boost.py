"""Mode buzz : quelques jours à fond (week-end, sortie d'un trailer…), puis retour au rythme normal tout seul.

Le 03/12 : 8 Shorts, 1 651 vues, presque tous les clips écartés par la note minimale 8 et la relecture IA
trop lente. Pendant le mode buzz :
- BOOST_LEVEL Shorts par jour (forçage du rythme, sans frein) ;
- note IA minimum BOOST_MIN_LLM (7 au lieu de 8, le seuil appris des stats est ignoré), et les clips sont montés
  dès 1 point en dessous : plus de clips GTA corrects en file ;
- pas de seuil « top 20 % de la semaine » (il écartait des clips bien notés) ;
- relecture IA : un seul essai, si l'IA ne répond pas le clip part sur sa 1re note (au lieu de 3 tours de tri) ;
  et deux fois plus de clips relus par tour.
Les garde-fous restent : clips hors GTA, en plusieurs parties ou trop vieux retirés, 30 min mini entre deux
Shorts, rien la nuit (QUIET_HOURS).

BOOST_AUTO_UNTIL (heure de Paris) lance le mode une seule fois, tout seul, au démarrage, jusqu'à cette date.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import notify, pace, platforms
from .config import get_settings
from .models import now

log = logging.getLogger(__name__)

KEY = "boost"  # {"until": iso UTC, "level": 20, "min_llm": 7, "since": iso UTC}
AUTO_KEY = "boost_auto"  # BOOST_AUTO_UNTIL déjà appliqué (on ne le relance pas si tu l'arrêtes)


def _raw() -> dict | None:
    try:
        b = json.loads(platforms._get(KEY) or "null")
        if isinstance(b, dict):
            return {**b, "until": datetime.fromisoformat(b["until"])}
    except (ValueError, TypeError, KeyError):
        pass
    return None


def active(at: datetime | None = None) -> dict | None:
    """Mode buzz en cours : {"until" (UTC sans fuseau), "level", "min_llm"}, sinon None."""
    b = _raw()
    return b if b and b["until"] > (at or now()) else None


def min_llm() -> float | None:
    """Note IA minimum pendant le mode buzz (None = mode coupé, les réglages normaux s'appliquent)."""
    b = active()
    return float(b["min_llm"]) if b else None


def start(until: datetime | None = None, days: float = 3, level: int | None = None,
          floor: float | None = None) -> dict:
    """Lance le mode buzz jusqu'à `until` (UTC sans fuseau, défaut : dans `days` jours)."""
    cfg = get_settings()
    end = until or now() + timedelta(days=max(0.0, float(days)))
    lvl = int(level or cfg.boost_level)
    fl = float(cfg.boost_min_llm if floor is None else floor)
    platforms._put(KEY, json.dumps({"until": end.isoformat(timespec="minutes"), "level": lvl, "min_llm": fl,
                                    "since": now().isoformat(timespec="minutes")}))
    pace.force(lvl, until=end)
    log.info("Mode buzz : %d Shorts/jour, note mini %g, jusqu'au %s", lvl, fl, _local(end))
    notify.send(f"🚀 Mode buzz jusqu'au {_local(end)} : {lvl} Shorts/jour, note IA mini {fl:g}, sans frein.")
    return active() or {}


def stop() -> None:
    """Arrêt tout de suite : réglages normaux et rythme auto."""
    if platforms._get(KEY) is not None:
        platforms._put(KEY, None)
        pace.unforce()


def check() -> dict | None:
    """Appelé à chaque tri de la file : lance le mode prévu par BOOST_AUTO_UNTIL (une fois), et range un mode
    terminé (le forçage du rythme s'arrête de lui-même à la même heure)."""
    cfg = get_settings()
    b = _raw()
    if b and b["until"] <= now():
        platforms._put(KEY, None)
        notify.send("🏁 Fin du mode buzz : retour à la note minimale et au rythme normaux.")
        b = None
    auto = auto_until()
    if auto and platforms._get(AUTO_KEY) != cfg.boost_auto_until:
        platforms._put(AUTO_KEY, cfg.boost_auto_until)
        if auto > now() and not b:
            return start(until=auto)
    return active()


def auto_until() -> datetime | None:
    """BOOST_AUTO_UNTIL (« 2026-12-06 23:59 », heure de Paris) en UTC sans fuseau, None si vide ou illisible."""
    raw = (get_settings().boost_auto_until or "").strip()
    if not raw:
        return None
    try:
        t = datetime.fromisoformat(raw.replace(" ", "T"))
    except ValueError:
        log.warning("BOOST_AUTO_UNTIL illisible : %s", raw)
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=ZoneInfo(get_settings().timezone))
    return t.astimezone(ZoneInfo("UTC")).replace(tzinfo=None)


def _local(t: datetime) -> str:
    return t.replace(tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo(get_settings().timezone)).strftime("%d/%m %H:%M")


def status() -> dict:
    b = active()
    cfg = get_settings()
    return {"on": bool(b), "until": _local(b["until"]) if b else "", "level": b["level"] if b else cfg.boost_level,
            "min_llm": b["min_llm"] if b else cfg.boost_min_llm}
