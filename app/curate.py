"""Tri de la file d'envoi : seuls les bons clips partent automatiquement, avec un titre qui leur est propre.

Constaté sur la chaîne : les Shorts publiés en rafale, en plusieurs parties, hors sujet (pas GTA) ou titrés
comme le live (« #GTAVI Live Stream 137 Heures ») font 0 à 1 vue, et entraînent les autres avec eux.
Les clips écartés restent dans « Clips » (statut annulé, raison indiquée) et peuvent être relancés à la main.
"""
from __future__ import annotations

import json
import logging
import math
import re
from datetime import timedelta
from pathlib import Path

from sqlmodel import col, select

from . import boost, db
from .config import get_settings
from .models import Clip, ClipInfo, Post, Source, Video, now
from .pipeline import engage, llm

log = logging.getLogger(__name__)

FORCED = "Relancé à la main"  # erreur posée par le bouton « Publier » : le tri automatique ne le retire plus
RESERVE = "Réserve : "  # clip juste sous le seuil appris : gardé, il part seulement quand la file serait vide
_PART = re.compile(r"\s*\(partie \d+/\d+\)$", re.I)


def is_reserve(post: Post) -> bool:
    return post.status == "pending" and (post.error or "").startswith(RESERVE)


RESCUE_KEY = "reserve_rescue_v2"  # v2 (18/12) : relectures hors échelle, les 2 plateformes
RESCUABLE = ("Retiré : Note de l'IA trop basse", "Retiré : Pas dans les", "Retiré : Recalé à la relecture")


def rescue_once() -> int:
    """Une seule fois, à l'arrivée de la réserve : les clips YouTube retirés récemment pour un seuil trop strict
    reviennent en file (le tri les remet en réserve, ou les retire s'ils sont vraiment trop faibles)."""
    from . import platforms

    cfg = get_settings()
    if not cfg.reserve or platforms._get(RESCUE_KEY):
        return 0
    since = now() - timedelta(hours=cfg.queue_max_hours or 36)
    n = 0
    with db.session() as s:
        rows = s.exec(select(Post, Clip).join(Clip, Clip.id == Post.clip_id).where(
            Post.status == "cancelled", Clip.status == "ready", Clip.created_at >= since)).all()
        for post, clip in rows:
            if (post.error or "").startswith(RESCUABLE) and clip.path and Path(clip.path).is_file():
                post.status, post.error = "pending", ""
                s.add(post)
                n += 1
                info = s.get(ClipInfo, clip.id)
                data = json.loads(info.data) if info and info.data else None
                if data is not None and data.get("polished") and "polish_cal" not in data:
                    # relue avant le 18/12 par une IA jamais calibrée : relecture hors échelle, ignorée
                    data["polish_cal"] = False
                    info.data = json.dumps(data, ensure_ascii=False)
                    s.add(info)
        s.commit()
    platforms._put(RESCUE_KEY, now().isoformat(timespec="minutes"))
    if n:
        log.info("Réserve : %d clip(s) retiré(s) récemment remis en file pour être triés à nouveau", n)
    return n


def base_min() -> float:
    """Note IA plancher : celle du mode buzz s'il est en cours, sinon PUBLISH_MIN_LLM."""
    b = boost.min_llm()
    return get_settings().publish_min_llm if b is None else b


def min_llm() -> float:
    """Note IA minimum : PUBLISH_MIN_LLM, relevée par l'apprentissage si les stats montrent mieux (0 = pas de minimum).
    Mode buzz : sa note, sans le seuil appris."""
    from . import learning
    if boost.min_llm() is not None:
        return base_min()
    base = get_settings().publish_min_llm
    return max(base, float(learning.current().get("min_llm") or 0)) if base > 0 else 0.0


def score_bar() -> float | None:
    """Score à atteindre pour partir tout seul : celui des PUBLISH_TOP_PCT % meilleurs clips des derniers jours.
    None tant qu'il n'y a pas assez de clips pour comparer (ou seuil coupé)."""
    cfg = get_settings()
    if cfg.publish_top_pct <= 0 or boost.active():  # mode buzz : tout clip assez bien noté part
        return None
    with db.session() as s:
        scores = s.exec(select(Clip.score).where(Clip.part <= 1, Clip.status != "failed",
                                                 Clip.created_at >= now() - timedelta(days=cfg.quality_days))).all()
    if len(scores) < max(1, cfg.quality_min_ref):
        return None
    ordered = sorted(scores, reverse=True)
    return float(ordered[max(0, math.ceil(len(ordered) * min(cfg.publish_top_pct, 100) / 100) - 1)])


def _n(note) -> str:
    """Note de l'IA lisible : « 7 » ou « 7.4 »."""
    return f"{round(float(note), 1):g}"


def reason(clip: Clip, video: Video, info: dict, keywords: str = "", bar: float | None = None,
           floor: float | None = None) -> str:
    """Pourquoi ce clip ne doit pas partir automatiquement ("" = il peut partir)."""
    cfg = get_settings()
    if info.get("kind") == "news":  # vidéo d'actu : sujet et script déjà notés à la création
        return news_reason(clip, info)
    if engage.has_placeholder(info.get("hook") or info.get("title", "")):
        return "Accroche ratée incrustée dans la vidéo (« X » au lieu du nom du streamer)"
    if info.get("comment_text"):
        from .pipeline import commentary
        if cfg.comment_share <= 0:
            return "Voix de commentaire coupée (COMMENT_SHARE=0)"
        # 23 et 24/12 : les premiers commentaires étaient plats et parfois faux
        if (info.get("comment_rules") or 0) < commentary.RULES:
            return "Voix de commentaire écrite avec d'anciennes règles"
    if not cfg.allow_parts and clip.part_count > 1:
        return "Clip en plusieurs parties (la suite n'est presque jamais vue en Shorts)"
    floor = base_min() if floor is None else floor
    why = note_reason(info, floor)
    if why:
        return why
    if bar is not None and clip.score < bar:
        return f"Pas dans les {cfg.publish_top_pct:g} % meilleurs clips de la semaine (seuls ceux-là partent)"
    if cfg.topic_only and not engage.topic(f"{video.title} {keywords}", f"{clip.title} {info.get('text', '')}"):
        return "Hors sujet : pas de GTA (la chaîne reste dans sa niche)"
    if cfg.queue_max_hours > 0 and now() - clip.created_at > timedelta(hours=cfg.queue_max_hours):
        return f"En attente depuis plus de {cfg.queue_max_hours:g} h : plus d'actualité"
    return ""


def forget_bad_review(info: dict) -> dict:
    """Infos sans leur relecture si l'IA qui l'a faite ne lisait pas les clips (calibrate.WORTHLESS) : le clip sera
    relu. Le 22/12, 125 des 174 envois en attente étaient dans ce cas."""
    from .pipeline import calibrate
    if info.get("polish_by") not in calibrate.WORTHLESS:
        return info
    return {k: v for k, v in info.items() if k not in ("polished", "polish_score", "polish_raw", "polish_by",
                                                       "polish_cal", "polish_shared")}


def second_note(info: dict) -> float | None:
    """Note de relecture, seulement si elle est sur notre échelle et vient d'une IA qui distingue nos bons Shorts des
    mauvais (calibrate.has_veto). Sinon elle ne sert qu'au titre et à la question : le 18/12, le petit modèle local relisait avec une médiane de 5,5 (1re lecture : 7,4) et
    la moyenne des deux recalait 75 clips sur 96. Absent (clips d'avant le 18/12) = considérée sur l'échelle."""
    if info.get("polish_cal") is False:
        return None
    return info.get("polish_score")


def final_note(info: dict) -> float | None:
    """Note retenue : moyenne des 2 lectures de l'IA si le clip a été relu (POLISH_AVERAGE), sinon la 1re."""
    note, second = info.get("llm"), second_note(info)
    if note is None:
        return None if second is None else float(second)
    if second is not None and get_settings().polish_average:
        return round((float(note) + float(second)) / 2, 1)
    return float(note)


def note_reason(info: dict, floor: float) -> str:
    """Refus lié aux notes de l'IA ("" = assez bien noté).
    Avec POLISH_AVERAGE, un clip à moins d'1 point du minimum à la 1re lecture attend sa relecture : c'est la
    moyenne des deux lectures qui décide (une seule lecture d'un petit modèle est trop bruitée, 14/12 : 26 Shorts
    recalés entre 4,2 et 7,8 en 24 h)."""
    if floor <= 0:
        return ""
    cfg = get_settings()
    note, second = info.get("llm"), second_note(info)
    if cfg.polish_average and note is not None and second is not None:
        avg = final_note(info)
        if avg < floor:
            return (f"Recalé à la relecture par l'IA (moyenne des 2 lectures {_n(avg)}/10 : {_n(note)} puis "
                    f"{_n(second)}, minimum {floor:g})")
        return ""
    waiting = (cfg.polish_average and cfg.polish and second is None and not info.get("polished")
               and info.get("kind") != "news")
    if note is not None and float(note) < floor and not (waiting and float(note) >= floor - 1):
        return f"Note de l'IA trop basse ({_n(note)}/10, minimum {floor:g})"
    if second is not None and float(second) < floor:
        return f"Recalé à la relecture par l'IA ({_n(second)}/10, minimum {floor:g})"
    return ""


POLISH_TRIES = 3  # relectures IA ratées (pas de réponse lisible) avant de laisser partir le clip sur sa 1re note


def publish_block(post: Post, clip: Clip, video: Video, info: dict, keywords: str = "") -> str:
    """Dernier contrôle juste avant l'envoi ("" = il peut partir). Le tri tourne toutes les 10 min mais l'envoi
    toutes les minutes : un clip monté entre deux tris partait sans que sa note soit vérifiée (01-02/12 : 4 Shorts
    notés 7,1 à 7,5 publiés moins d'une minute après leur montage, sans 2e relecture, minimum 8)."""
    if post.error == FORCED:
        return ""  # relancé à la main : ton choix prime
    cfg, info = get_settings(), forget_bad_review(info)
    why = reason(clip, video, info, keywords, None, base_min())
    if why:
        return why
    if cfg.polish and info.get("kind") != "news" and not info.get("polished"):
        return "En attente de la relecture par l'IA"
    return ""


def news_reason(clip: Clip, info: dict) -> str:
    """Une vidéo d'actu part si son sujet a été bien noté et qu'elle est encore d'actualité (24 h max)."""
    cfg = get_settings()
    note = info.get("llm")
    if cfg.news_min_score > 0 and note is not None and float(note) < cfg.news_min_score:
        return f"Sujet d'actu trop faible ({_n(note)}/10, minimum {cfg.news_min_score:g})"
    limit = min(cfg.queue_max_hours or 24, 24)
    if now() - clip.created_at > timedelta(hours=limit):
        return f"Actu en attente depuis plus de {limit:g} h : plus d'actualité"
    return ""


def published_titles(days: float | None = None) -> list[str]:
    """Titres publiés ces TITLE_MEMORY_DAYS derniers jours : un nouveau titre ne doit ressembler à aucun."""
    days = get_settings().title_memory_days if days is None else days
    with db.session() as s:
        rows = s.exec(select(Clip.title).join(Post, Post.clip_id == Clip.id).where(
            col(Post.status).in_(["published", "manual"]), Post.published_at >= now() - timedelta(days=days))).all()
    return [_PART.sub("", t or "") for t in rows if t]


def retitle(clip: Clip, video: Video, info: dict, recent: list[str]) -> str | None:
    """Nouveau titre si celui du clip recopie le live ou un titre déjà publié, sinon None."""
    if info.get("kind") == "news":  # le titre d'une actu reprend forcément le sujet de l'article
        return None
    base = _PART.sub("", clip.title or "")
    fixed = engage.fix_title(base, video.title, recent, info.get("text", ""), info.get("hook", ""))
    if fixed and fixed != base:
        suffix = clip.title[len(base):]
        return (fixed + suffix)[:100]
    return None


def polish(clip: Clip, info: dict, recent: list[str], guidance: str) -> dict | None:
    """Relecture par l'IA avant l'envoi : 2e note (avec les leçons des stats), titre et question revus.
    Renvoie les infos mises à jour, ou None si l'IA n'a pas répondu."""
    base = _PART.sub("", clip.title or "")
    if not info.get("text", "").strip():
        return {**info, "polished": True}  # rien à relire
    # texte complet du clip (dedupe_text, 3 000 car.) : « text » est coupé à 400 caractères, l'IA relisait un
    # début de clip et le notait bien plus bas (16/12 : 7,5 puis 4,7 pour le même clip)
    res = llm.polish(info.get("dedupe_text") or info.get("text", ""), base, info.get("hook", ""), guidance, recent)
    if not res:
        return None
    note, title, question = res
    bonus = float(info.get("signal_bonus") or 0)  # même bonus qu'à la 1re note (rafale du chat, cris)
    from .pipeline import calibrate
    who = llm.last_judge()
    out = {**info, "polished": True, "polish_score": min(10.0, round(note + bonus, 1)), "polish_raw": note,
           "title_before": base, "polish_by": who, "polish_cal": calibrate.has_veto(who)}
    title = engage.tidy_title(title)
    citation = (info.get("exp") or {}).get("title") == "citation"  # essai du style de titre : on le garde tel quel
    if title and not citation and not engage.too_close(title, "", recent) and not engage.bad_title(title) \
            and not engage.looks_english(title):
        out["polished_title"] = title
    q = engage.clean_question(question) if question else ""
    if q and not info.get("question"):  # la question déjà incrustée en fin de vidéo reste celle de la légende
        out["question"] = q
    return out


SHARED_POLISH = ("polished", "polish_score", "polish_raw", "polish_by", "polish_cal", "polished_title", "question")


def sibling_polish(s, clip: Clip, info: dict) -> dict | None:
    """Relecture de l'autre version du même moment (YouTube court / TikTok > 1 min, même groupe), reprise telle
    quelle : une seule relecture IA par moment (l'IA est le goulot du traitement)."""
    for other in s.exec(select(Clip).where(Clip.group == clip.group, Clip.id != clip.id)).all():
        row = s.get(ClipInfo, other.id)
        try:
            data = forget_bad_review(json.loads(row.data) if row and row.data else {})
        except ValueError:
            continue
        if data.get("polished") and data.get("polish_score") is not None:
            return {**info, **{k: data[k] for k in SHARED_POLISH if k in data}, "polish_shared": other.id}
    return None


def run() -> dict:
    """Retire de la file les clips qui feraient baisser la chaîne et corrige les titres recopiés.
    Les clips qui passent le seuil sont d'abord relus par l'IA (2e note, meilleur titre).
    Renvoie {"cancelled": n, "retitled": n, "polished": n}."""
    out = {"cancelled": 0, "retitled": 0, "polished": 0}
    try:
        boost.check()  # mode buzz prévu (BOOST_AUTO_UNTIL) ou terminé
    except Exception:
        log.exception("Mode buzz : vérification impossible")
    out["rescued"] = rescue_once()
    with db.session() as s:
        rows = s.exec(select(Post, Clip, Video).join(Clip, Clip.id == Post.clip_id)
                      .join(Video, Video.id == Clip.video_id)
                      .where(Post.status == "pending", Clip.status == "ready")).all()
        if not rows:
            return out
        infos = {i.clip_id: i for i in s.exec(select(ClipInfo).where(
            col(ClipInfo.clip_id).in_([c.id for _, c, _ in rows]))).all()}
        keywords = {x.id: x.keywords or "" for x in s.exec(select(Source)).all()}
    recent = published_titles()
    cfg = get_settings()
    bar, floor = score_bar(), min_llm()
    buzz = boost.active() is not None
    polish_left = cfg.polish_per_run * (2 if buzz else 1) if cfg.polish else 0
    max_tries = 1 if buzz else POLISH_TRIES  # mode buzz : l'IA ne répond pas → part sur sa 1re note sans attendre
    guidance = ""
    if polish_left:
        from . import learning
        guidance = learning.guidance(learning.current())
    done_titles: dict[int, str] = {}
    reserve: list[tuple[float, int]] = []
    with db.session() as s:
        for post, clip, video in sorted(rows, key=lambda r: -r[1].score):
            try:
                info = forget_bad_review(json.loads(infos[clip.id].data) if clip.id in infos else {})
            except ValueError:
                info = {}
            forced = post.error == FORCED
            kw = keywords.get(video.source_id, "")
            # relu dès qu'il peut partir, réserve comprise : rien ne part sans la 2e note (voir publish_block)
            can_go = reason(clip, video, info, kw, bar, floor) == "" or (
                cfg.reserve and reason(clip, video, info, kw, None, base_min()) == "")
            if not info.get("polished") and info.get("platform"):
                shared = sibling_polish(s, clip, info)  # l'autre version du même moment est déjà relue
                if shared is not None:
                    info = shared
                    s.merge(ClipInfo(clip_id=clip.id, data=json.dumps(info, ensure_ascii=False)))
                    s.commit()
                    clip = s.get(Clip, clip.id)
            if not forced and clip.id not in done_titles and can_go and polish_left > 0 \
                    and not info.get("polished"):
                polish_left -= 1
                better = polish(clip, info, recent, guidance)
                if better is None:
                    polish_left = 0  # IA indisponible : on n'insiste pas ce tour-ci
                    tries = int(info.get("polish_tries") or 0) + 1
                    info = {**info, "polish_tries": tries}
                    if tries >= max_tries:  # l'IA n'arrive pas à le relire : il part sur sa 1re note
                        info["polished"] = True
                        log.warning("Relecture IA impossible après %d essais : « %s » garde sa 1re note",
                                    tries, clip.title)
                    s.merge(ClipInfo(clip_id=clip.id, data=json.dumps(info, ensure_ascii=False)))
                    s.commit()
                    clip = s.get(Clip, clip.id)
                else:
                    info = better
                    s.merge(ClipInfo(clip_id=clip.id, data=json.dumps(info, ensure_ascii=False)))
                    c = s.get(Clip, clip.id)
                    new_title = info.get("polished_title")
                    if new_title and new_title != _PART.sub("", c.title):
                        log.info("Titre amélioré : « %s » → « %s »", c.title, new_title)
                        c.title = (new_title + c.title[len(_PART.sub("", c.title)):])[:100]
                        s.add(c)
                    # écrit tout de suite : sinon la base reste verrouillée pendant les appels suivants à l'IA
                    # (« database is locked » ailleurs dans le worker, qui avait arrêté l'enregistrement des lives)
                    s.commit()
                    clip = s.get(Clip, clip.id)
                    out["polished"] += 1
            if not forced:
                why = reason(clip, video, info, kw, bar, floor)
                p = s.get(Post, post.id)
                if p.status != "pending" or p.error == FORCED:
                    continue  # publié, marqué à la main ou relancé pendant le tri (une relecture dure ~1 min)
                if why and cfg.reserve and info.get("kind") != "news" \
                        and reason(clip, video, info, kw, None, base_min()) == "":
                    # seulement sous le seuil appris (note relevée, top %) : bon clip quand même, gardé en réserve
                    if p.error != RESERVE + why:
                        p.error = RESERVE + why
                        s.add(p)
                        s.commit()
                    reserve.append((p.platform, clip.score, p.id))
                elif why:
                    p.status, p.error = "cancelled", f"Retiré : {why}"
                    s.add(p)
                    s.commit()
                    out["cancelled"] += 1
                    continue
                elif is_reserve(p):  # repasse au-dessus du seuil : part normalement
                    p.error = ""
                    s.add(p)
                    s.commit()
            if clip.id in done_titles:
                continue
            mine = recent
            if info.get("platform"):  # même moment monté pour l'autre plateforme : même titre permis
                mine = [t for t in recent if t != _PART.sub("", clip.title or "")]
            new = retitle(clip, video, info, mine)
            c = s.get(Clip, clip.id)
            if new:
                log.info("Titre corrigé : « %s » → « %s »", c.title, new)
                c.title = new
                s.add(c)
                s.commit()
                c = s.get(Clip, clip.id)
                out["retitled"] += 1
            done_titles[clip.id] = c.title
            recent.insert(0, _PART.sub("", c.title))
        # réserve pleine : les moins bons partent. Comptée par plateforme : la file de TikTok (en pause) ne prend
        # plus les places de YouTube (20 places partagées, ~11 pour YouTube : de bons clips frais retirés aussitôt)
        kept = 0
        for platform in sorted({r[0] for r in reserve}):
            mine = sorted(((sc, pid) for pl, sc, pid in reserve if pl == platform), reverse=True)
            kept = max(kept, min(len(mine), max(0, cfg.reserve_max)))
            for _, pid in mine[max(0, cfg.reserve_max):]:
                p = s.get(Post, pid)
                p.status, p.error = "cancelled", f"Retiré : réserve pleine ({p.error[len(RESERVE):]})"
                s.add(p)
                out["cancelled"] += 1
        out["reserve"] = kept
        s.commit()
    if out["cancelled"] or out["retitled"]:
        log.info("File d'envoi triée : %d clip(s) retiré(s), %d titre(s) corrigé(s)", out["cancelled"],
                 out["retitled"])
    return out
