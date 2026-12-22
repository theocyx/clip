"""Quels moments montent jusqu'au montage : seulement ceux qui ont une vraie chance de partir.

Constaté le 22/12 : ~350 moments montés par jour en deux versions pour ~15 envois par plateforme. Le montage prenait
7,6 des 11,7 min de traitement de chaque morceau de live, 75 à 98 morceaux par jour étaient abandonnés faute de temps
et les clips jamais publiés remplissaient le disque (55 à 65 Go par jour).

Maintenant, avant de monter : 1. l'IA relit le moment (même relecture qu'avant l'envoi, voir curate.polish) et un
moment recalé n'est pas monté ; 2. le moment doit faire partie des RENDER_PER_DAY meilleurs d'une journée, comparé à
tous ceux des dernières 48 h (note × poids du streamer, comme la file d'envoi)."""
from __future__ import annotations

import json
from datetime import timedelta

from sqlmodel import col, func, select

from .. import db
from ..config import get_settings
from ..models import Clip, ClipInfo, Post, Setting, Video, now

KEY = "render_values"  # [[heure, valeur], …] des moments assez bons, montés ou non
WINDOW_H = 48
LOW_QUEUE = 8  # file d'une plateforme presque vide : tout moment assez bien noté est monté


def per_day() -> int:
    """Moments montés par jour au plus (0 = pas de limite), relevé si le rythme forcé ou le mode buzz demande plus."""
    from .. import pace
    n = get_settings().render_per_day
    return max(n, 2 * pace.level()) if n > 0 and pace.forced() else max(0, n)


def value(score: float, source_id: int | None) -> float:
    from .. import growth
    return round(float(score) * growth.source_factor(source_id), 4)


def _seed() -> list[list[float]]:
    """1er passage : les clips déjà montés ces 48 h servent de comparaison, un par moment."""
    from .. import curate
    floor, out, seen = curate.base_min(), [], set()
    with db.session() as s:
        rows = s.exec(select(Clip, ClipInfo, Video.source_id).join(ClipInfo, ClipInfo.clip_id == Clip.id)
                      .join(Video, Video.id == Clip.video_id)
                      .where(Clip.status == "ready", Clip.part <= 1,
                             Clip.created_at >= now() - timedelta(hours=WINDOW_H))
                      .order_by(col(Clip.id))).all()
    for clip, info, source_id in rows:
        try:
            data = json.loads(info.data or "{}")
        except ValueError:
            continue
        if clip.group in seen or data.get("kind") == "news" or data.get("llm") is None \
                or curate.note_reason(data, floor):
            continue
        seen.add(clip.group)
        out.append([clip.created_at.timestamp(), value(clip.score, source_id)])
    return out


def _history() -> list[list[float]]:
    with db.session() as s:
        row = s.get(Setting, KEY)
    if not row:
        return _seed()
    try:
        return [x for x in json.loads(row.value) if x[0] >= now().timestamp() - WINDOW_H * 3600]
    except (ValueError, TypeError, IndexError):
        return []


def record(values: list[float]) -> None:
    """Note les moments assez bons (montés ou non) : c'est à eux que les suivants seront comparés."""
    if not values:
        return
    hist = _history() + [[now().timestamp(), v] for v in values]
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
    """Valeur à atteindre pour être monté : celle du dernier des RENDER_PER_DAY × 2 meilleurs moments des 48
    dernières heures. 0 = pas encore assez de moments pour comparer, ou file presque vide."""
    k = round(per_day() * WINDOW_H / 24)
    if k <= 0 or queue_is_low():
        return 0.0
    vals = sorted((v for _, v in _history()), reverse=True)
    return vals[k - 1] if len(vals) >= k else 0.0
