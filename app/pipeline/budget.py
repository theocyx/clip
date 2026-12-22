"""Quels moments montent jusqu'au montage : seulement ceux qui ont une vraie chance de partir.

Constaté le 22/12 : ~350 moments montés par jour en deux versions pour ~15 envois par plateforme. Le montage prenait
7,6 des 11,7 min de traitement de chaque morceau de live, 75 à 98 morceaux par jour étaient abandonnés faute de temps
et les clips jamais publiés remplissaient le disque (55 à 65 Go par jour).

Maintenant, avant de monter : 1. l'IA relit le moment (même relecture qu'avant l'envoi, voir curate.polish) et un
moment recalé n'est pas monté ; 2. le moment doit faire partie des RENDER_PER_DAY meilleurs d'une journée, comparé à
tous ceux des dernières 48 h (note × poids du streamer, comme la file d'envoi).

La barre suit ce qui est vraiment monté : elle descend quand on monte moins que prévu, jusqu'à disparaître, et
remonte quand on monte plus. Le premier soir, elle était comparée aux clips d'avant ce tri et ne bougeait pas :
2 moments montés en 1 h 50, seuls 3 streamers sur 107 pouvaient l'atteindre."""
from __future__ import annotations

import json
import math

from sqlmodel import func, select

from .. import db
from ..config import get_settings
from ..models import Post, Setting, now

KEY = "render_values_v2"  # [[heure, valeur, 1 si monté], …] des moments assez bons
WINDOW_H = 48
PACE_H = 6  # rythme de montage mesuré sur ces dernières heures
LOW_QUEUE = 8  # file d'une plateforme presque vide : tout moment assez bien noté est monté


def per_day() -> int:
    """Moments montés par jour au plus (0 = pas de limite), relevé si le rythme forcé ou le mode buzz demande plus."""
    from .. import pace
    n = get_settings().render_per_day
    return max(n, 2 * pace.level()) if n > 0 and pace.forced() else max(0, n)


def value(score: float, source_id: int | None) -> float:
    from .. import growth
    return round(float(score) * growth.source_factor(source_id), 4)


def _history() -> list[list[float]]:
    with db.session() as s:
        row = s.get(Setting, KEY)
    try:
        return [x for x in json.loads(row.value) if x[0] >= now().timestamp() - WINDOW_H * 3600] if row else []
    except (ValueError, TypeError, IndexError):
        return []


def record(moments: list[tuple[float, bool]]) -> None:
    """Note les moments assez bons (valeur, monté ou non) : c'est à eux que les suivants seront comparés."""
    if not moments:
        return
    hist = _history() + [[now().timestamp(), v, int(mounted)] for v, mounted in moments]
    with db.session() as s:
        s.merge(Setting(key=KEY, value=json.dumps(hist), updated_at=now()))
        s.commit()


def queue_is_low() -> bool:
    """Une plateforme active n'a presque plus rien à envoyer."""
    from .. import platforms
    with db.session() as s:
        for p in platforms.PLATFORMS:
            if platforms.enabled(p) and s.exec(select(func.count(Post.id)).where(
                    Post.platform == p, Post.status == "pending")).one() < LOW_QUEUE:
                return True
    return False


def bar() -> float:
    """Valeur à atteindre pour être monté : celle du dernier des meilleurs moments récents, au rythme de
    RENDER_PER_DAY par jour. 0 = tout moment assez bien noté est monté (file presque vide, ou très en retard sur le
    rythme prévu)."""
    n = per_day()
    if n <= 0 or queue_is_low():
        return 0.0
    hist, t = _history(), now().timestamp()
    due = n * PACE_H / 24
    done = sum(1 for x in hist if x[2] and x[0] >= t - PACE_H * 3600)
    if done < due / 4:
        return 0.0
    hours = max(PACE_H, (t - min(x[0] for x in hist)) / 3600)
    # en avance : seuls les tout meilleurs passent (rang divisé, au plus par 2) ; en retard : la barre descend d'autant,
    # même si les moments d'hier étaient meilleurs que ceux d'aujourd'hui
    k = math.ceil(n * hours / 24 * max(0.5, min(1.0, due / done)))
    vals = sorted((x[1] for x in hist), reverse=True)
    return round(vals[k - 1] * min(1.0, done / due), 4) if len(vals) >= k else 0.0
