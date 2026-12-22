"""Amélioration continue du montage, réglage par réglage.

Chaque nouvelle vidéo utilise la meilleure version connue de chaque réglage (voix, débit, zoom, sous-titres…).
Une part des vidéos (EXPERIMENT_RATE, 25 % par défaut) essaie une autre version d'UN SEUL réglage : on sait
ainsi à quoi attribuer la différence. Quand les stats arrivent (performance 0-1 de `learning.performances`,
même âge, même plateforme), on compare les versions entre vidéos du même type (clip, actu, histoire) ; une
version qui fait nettement mieux sur au moins EXPERIMENT_MIN vidéos devient la version par défaut, et les essais
continuent pour suivre les goûts du public.

Les meilleures et les pires vidéos d'actu / d'histoire servent aussi d'exemples à l'IA qui écrit les suivantes
(`examples`)."""
from __future__ import annotations

import json
import logging
import random

from sqlmodel import col, select

from . import db
from .config import get_settings
from .models import ClipInfo

log = logging.getLogger(__name__)

KINDS = {"clip": "Clips", "news": "Actus", "story": "Histoires"}
PACE = {"posee": 0.94, "normale": 1.0, "rapide": 1.07}  # multiplicateur du débit de la voix
LABELS = {"on": "avec", "off": "sans", "posee": "posée", "normale": "normale", "rapide": "rapide",
          "abonne": "« Abonne-toi »", "partage": "« Envoie ça à un pote »", "suite": "« La suite demain : abonne-toi »",
          "action": "« Streamer fait X »", "citation": "« citation » du streamer",
          "titre": "texte choc", "pic": "début sur le pic", "zoom": "zoom d'entrée", "question": "question à l'écran"}
OPENINGS = ["titre", "pic", "zoom", "question"]  # accroches des 2 premières secondes (essai « opening »)
ALIASES = {("cta", "on"): "abonne"}  # anciennes valeurs enregistrées (PR #57 : « cta » = on/off)
MARGIN = 0.05  # écart de performance (0-1) nécessaire pour détrôner la version par défaut


def _voices(raw: str, default: str) -> list[str]:
    out = [v.strip() for v in (raw or "").split(",") if v.strip()]
    return list(dict.fromkeys(([default] if default else []) + out))


def factors(kind: str) -> dict[str, dict]:
    """{réglage: {"label", "variants", "default"}} pour un type de vidéo. La version par défaut vient du .env."""
    s = get_settings()
    onoff = lambda b: "on" if b else "off"  # noqa: E731
    if kind == "clip":
        return {
            "zoom": {"label": "Zoom sur la réaction", "variants": ["off", "on"], "default": onoff(s.punch_zoom)},
            "keywords": {"label": "Mots forts en couleur (sous-titres)", "variants": ["off", "on"],
                         "default": onoff(s.sub_keywords)},
            "pop": {"label": "Sous-titres qui rebondissent", "variants": ["on", "off"], "default": onoff(s.sub_pop)},
            # essais faits pour les interactions : jugés sur les likes / commentaires / partages (metric « eng »)
            "ask": {"label": "Question à l'écran en fin de clip", "variants": ["off", "on"],
                    "default": onoff(s.end_card), "metric": "eng"},
            # appel à l'écran : son but est l'abonnement, jugé sur les abonnés gagnés pour 1000 vues (« subs »)
            "cta": {"label": "Appel à l'écran en fin de clip", "variants": ["off", "abonne", "partage", "suite"],
                    "default": "suite" if s.clip_cta else "off", "metric": "subs"},
            "rappel": {"label": "Rappel « like + abonne-toi » au milieu du clip", "variants": ["on", "off"],
                       "default": onoff(s.clip_like_sub), "metric": "subs"},
            # titre : jugé sur les vues ; testé sur TITLE_TEST_SHARE des clips tant qu'il n'est pas tranché
            "title": {"label": "Style du titre", "variants": ["action", "citation"],
                      "default": s.clip_title_style if s.clip_title_style in ("action", "citation") else "action",
                      "ab": s.title_test_share},
            # voix qui raconte et commente (COMMENT_SHARE des clips, tirage dans process.render_moments) : comparée ici,
            # mais jamais généralisée toute seule, c'est au propriétaire de la chaîne de décider
            "comment": {"label": "Voix qui commente", "variants": ["off", "on"], "default": "off", "manual": True},
            # accroche des 2 premières secondes : jugée sur la rétention (on reste ou on swipe) et les vues ;
            # varie à chaque clip tant qu'une ouverture manque de mesures, puis la meilleure est favorisée
            "opening": {"label": "Accroche des 2 premières secondes", "variants": list(OPENINGS),
                        "default": s.opening_default if s.opening_default in OPENINGS else "titre",
                        "metric": "hook", "bandit": True},
        }
    if (s.news_tts or "").lower() != "edge":  # voix Piper locale : une seule voix, seul le débit varie
        return {"pace": {"label": "Débit de la voix", "variants": list(PACE), "default": "normale"}}
    story = kind == "story"
    default = s.story_edge_voice if story else s.news_edge_voice
    return {
        "voice": {"label": "Voix", "variants": _voices(s.story_voices if story else s.news_voices, default),
                  "default": default},
        "pace": {"label": "Débit de la voix", "variants": list(PACE), "default": "normale"},
    }


def label(variant: str) -> str:
    if variant.startswith("fr-") and variant.endswith("Neural"):  # fr-FR-RemyMultilingualNeural → Remy
        return variant.split("-")[-1].replace("MultilingualNeural", "").replace("Neural", "")
    return LABELS.get(variant, variant)


def kind_of(info: dict) -> str:
    if info.get("kind") == "compil":  # vidéo longue : jamais comparée aux Shorts
        return "compil"
    if info.get("kind") == "news":
        return "story" if info.get("story") else "news"
    return "clip"


def measured(kind: str, perf: dict[int, float] | None = None) -> list[tuple[float, dict]]:
    """[(performance, infos du clip + « _cid »)] des vidéos mesurées de ce type."""
    if perf is None:
        from . import learning

        perf = learning.performances()
    if not perf:
        return []
    with db.session() as s:
        rows = s.exec(select(ClipInfo).where(col(ClipInfo.clip_id).in_(list(perf)))).all()
    out = []
    for r in rows:
        try:
            info = json.loads(r.data)
        except ValueError:
            continue
        if kind_of(info) == kind:
            out.append((perf[r.clip_id], {**info, "_cid": r.clip_id}))
    return out


def results(kind: str, perf: dict[int, float] | None = None,
            eng: dict[int, float] | None = None,
            subs: dict[int, float] | None = None) -> dict[str, dict[str, list[float]]]:
    """{réglage: {version: [performances]}} des vidéos qui ont noté leurs versions. Les réglages faits pour les
    interactions (metric « eng ») sont jugés sur le taux de likes / commentaires / partages, ceux faits pour
    l'abonnement (metric « subs ») sur les abonnés gagnés pour 1000 vues."""
    specs = factors(kind)
    metrics = {sp.get("metric") for sp in specs.values()}
    hook: dict[int, float] = {}
    if "hook" in metrics:
        from . import learning

        try:
            hook = learning.hook_scores(perf)
        except Exception as e:
            log.debug("Rétention illisible : %s", e)
    if eng is None and "eng" in metrics:
        from . import learning

        try:
            eng = learning.engagement()
        except Exception as e:  # base pas prête : on juge sur la performance générale
            log.debug("Taux d'interaction illisible : %s", e)
            eng = {}
    if subs is None and "subs" in metrics:
        from . import learning

        try:
            subs = learning.sub_conversion()
        except Exception as e:
            log.debug("Abonnés par vidéo illisibles : %s", e)
            subs = {}
    by_metric = {"eng": eng or {}, "subs": subs or {}}
    table: dict[str, dict[str, list[float]]] = {}
    for p, info in measured(kind, perf):
        for f, v in (info.get("exp") or {}).items():
            v = ALIASES.get((f, str(v)), str(v))
            metric = (specs.get(f) or {}).get("metric")
            if metric in by_metric:
                if info["_cid"] not in by_metric[metric]:
                    continue  # trop peu de vues (ou abonnés pas encore relevés) pour juger
                p_f = by_metric[metric][info["_cid"]]
            elif metric == "hook":
                p_f = hook.get(info["_cid"], p)
            else:
                p_f = p
            table.setdefault(f, {}).setdefault(v, []).append(p_f)
    return table


def score(vals: list[float]) -> float:
    """Moyenne tirée vers 0,5 quand il y a peu de vidéos (2 vidéos « moyennes » fictives)."""
    return (sum(vals) + 1.0) / (len(vals) + 2)


def need_for(spec: dict) -> int:
    s = get_settings()
    return max(1, s.opening_min if spec.get("bandit") else s.experiment_min)


def winner(spec: dict, vals: dict[str, list[float]]) -> str:
    """Version à utiliser : la version par défaut, sauf si une autre fait nettement mieux sur assez de vidéos."""
    need = need_for(spec)
    best = spec["default"]
    if spec.get("manual"):
        return best
    ref = vals.get(best, [])
    if len(ref) < need:
        return best
    top = score(ref) + MARGIN
    for v in spec["variants"]:
        got = vals.get(v, [])
        if v != best and len(got) >= need and score(got) > top:
            best, top = v, score(got)
    return best


def bandit(spec: dict, vals: dict[str, list[float]], rng: random.Random) -> str:
    """Choix d'une version parmi plusieurs (accroche) : tant qu'une version a moins de OPENING_MIN vidéos
    mesurées, on alterne en prenant la moins essayée (chaque clip a une ouverture différente). Ensuite la
    meilleure est utilisée, sauf OPENING_EXPLORE des clips qui continuent d'essayer les autres."""
    need = need_for(spec)
    counts = {v: len(vals.get(v, [])) for v in spec["variants"]}
    if min(counts.values()) < need:
        least = min(counts.values())
        return rng.choice([v for v in spec["variants"] if counts[v] == least])
    best = winner(spec, vals)
    if rng.random() < get_settings().opening_explore:
        others = [v for v in spec["variants"] if v != best]
        least = min(counts[v] for v in others)
        return rng.choice([v for v in others if counts[v] == least])
    return best


def choose(kind: str, rng: random.Random | None = None, perf: dict[int, float] | None = None) -> dict[str, str]:
    """Versions pour une nouvelle vidéo : les meilleures connues, sauf (EXPERIMENT_RATE) un réglage pris au hasard
    qui essaie une autre version (la moins testée d'abord)."""
    rng = rng or random
    s = get_settings()
    specs = factors(kind)
    if not s.experiments:
        return {f: spec["default"] for f, spec in specs.items()}
    try:
        table = results(kind, perf)
    except Exception as e:  # base pas prête… : versions par défaut, jamais de blocage du montage
        log.debug("Résultats des essais illisibles : %s", e)
        table = {}
    out = {f: winner(spec, table.get(f, {})) for f, spec in specs.items()}
    for f, spec in specs.items():  # accroche : variée à chaque clip, indépendamment des autres essais
        if spec.get("bandit") and s.opening_test:
            out[f] = bandit(spec, table.get(f, {}), rng)
            if out[f] != spec["default"]:
                log.info("Accroche (%s) : %s", KINDS.get(kind, kind), label(out[f]))
    need = max(1, s.experiment_min)
    for f, spec in specs.items():  # essai A/B rapide (moitié des vidéos) tant qu'une version manque de mesures
        counts = {v: len(table.get(f, {}).get(v, [])) for v in spec["variants"]}
        if spec.get("ab") and not spec.get("bandit") and s.experiment_rate > 0 and min(counts.values()) < need and rng.random() < spec["ab"]:
            others = [v for v in spec["variants"] if v != out[f]]
            least = min(counts[v] for v in others)
            out[f] = rng.choice([v for v in others if counts[v] == least])
            log.info("Essai A/B (%s) : « %s » = %s", KINDS.get(kind, kind), spec["label"], label(out[f]))
            return out
    testable = [f for f, spec in specs.items() if len(spec["variants"]) > 1 and not spec.get("bandit") and not spec.get("manual")]
    if testable and rng.random() < s.experiment_rate:
        f = rng.choice(testable)
        others = [v for v in specs[f]["variants"] if v != out[f]]
        counts = {v: len(table.get(f, {}).get(v, [])) for v in others}
        least = min(counts.values())
        out[f] = rng.choice([v for v in others if counts[v] == least])
        log.info("Amélioration continue (%s) : essai « %s » = %s", KINDS.get(kind, kind), specs[f]["label"],
                 label(out[f]))
    return out


def on(exp: dict, factor: str) -> bool:
    return exp.get(factor) == "on"


def value(exp: dict, factor: str) -> str:
    v = str(exp.get(factor, ""))
    return ALIASES.get((factor, v), v)


def pace(exp: dict) -> float:
    return PACE.get(exp.get("pace", "normale"), 1.0)


def summary(perf: dict[int, float] | None = None) -> list[dict]:
    """Lignes du tableau « Amélioration continue » de la page Stats."""
    if perf is None:
        from . import learning

        perf = learning.performances()
    rows = []
    for kind, kind_label in KINDS.items():
        table = results(kind, perf)
        for f, spec in factors(kind).items():
            vals = table.get(f, {})
            win = winner(spec, vals)
            for v in spec["variants"]:
                got = vals.get(v, [])
                rows.append({"kind": kind_label, "factor": spec["label"], "variant": label(v), "n": len(got),
                             "perf": (sum(got) / len(got)) if got else None, "default": v == spec["default"],
                             "used": v == win})
    return rows


def insights(perf: dict[int, float] | None = None) -> list[str]:
    """Phrases pour « Ce que l'outil a appris » quand une version a détrôné le réglage par défaut."""
    out = []
    for kind, kind_label in KINDS.items():
        table = results(kind, perf)
        for f, spec in factors(kind).items():
            win = winner(spec, table.get(f, {}))
            if spec.get("manual"):
                vals = table.get(f, {})
                got = vals.get("on", [])
                if min(len(got), len(vals.get("off", []))) >= need_for(spec):
                    better = winner({**spec, "manual": False}, vals) == "on"
                    out.append(f"{kind_label} : « {spec['label']} » "
                               + ("fait nettement mieux" if better else "ne fait pas mieux")
                               + f" que les clips sans ({len(got)} vidéos avec) : à toi de décider.")
            elif win != spec["default"]:
                got = table[f][win]
                out.append(f"{kind_label} : « {spec['label']} » {label(win)} fait mieux que "
                           f"{label(spec['default'])} ({len(got)} vidéos) : adopté par défaut.")
    return out


def examples(kind: str, perf: dict[int, float] | None = None, n_top: int = 3, n_flop: int = 2) -> dict:
    """Meilleures et pires vidéos mesurées de ce type (titre, accroche, 1re phrase), pour guider l'IA."""
    rows = sorted(measured(kind, perf), key=lambda x: -x[0])
    if len(rows) < max(4, n_top + n_flop):
        return {"top": [], "flop": []}
    pick = lambda info: {"title": info.get("title", ""), "hook": info.get("hook", ""),  # noqa: E731
                         "opening": (info.get("text") or "").split(". ")[0][:200]}
    return {"top": [pick(i) for _, i in rows[:n_top]], "flop": [pick(i) for _, i in rows[-n_flop:][::-1]]}
