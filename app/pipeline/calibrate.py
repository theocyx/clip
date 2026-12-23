"""Calibrage des IA qui notent les clips : « 8/10 » veut dire « aussi bon que nos meilleurs Shorts ».

Chaque IA a sa propre échelle. Le 16/12, nos 12 Shorts GTA les plus vus (1 000 à 28 500 vues) recevaient environ
4/10 de toutes les IA, et seules 2 notes sur 59 atteignaient 8 : le minimum de publication (PUBLISH_MIN_LLM=8)
était inatteignable, et un même clip passait de 7,5 à 4,7 selon l'IA qui le relisait.

Le calibrage fait noter à chaque IA (avec les vraies consignes de notation et de relecture) nos meilleurs et nos
pires Shorts déjà publiés, puis décale ses notes pour que la médiane de nos meilleurs tombe à LLM_CALIB_TARGET
(8). Une IA qui ne sépare pas les deux groupes (écart des médianes < LLM_CALIB_MIN_GAP) ne note plus les clips :
elle sert encore aux titres et aux actus. Une IA pas encore calibrée (quota épuisé pendant la mesure) prend le
décalage médian des autres. Refait chaque semaine (LLM_CALIB_DAYS) et dès qu'une IA change de modèle.
"""
from __future__ import annotations

import json
import logging
import re
import statistics
import threading
import time
from pathlib import Path

from ..config import get_settings

log = logging.getLogger(__name__)

KEY = "judge_calibration"
KINDS = ("rate", "polish")
# IA dont toutes les notes passées sont sans valeur : elles ne jugent plus, et leurs relectures sont ignorées (le 22/12,
# le routeur « auto » de LLM.kiwi recopiait des bouts de la consigne au lieu de répondre)
WORTHLESS = ("llmkiwi|auto",)
MIN_CALIBRATED = 3  # autant d'IA en ligne calibrées : une nouvelle attend son calibrage avant de juger
MAX_PUB = 0.25  # part de nos Shorts publiés prise pour de la pub : au-dessus, l'IA ne note jamais nos clips
_cache: dict = {"at": 0.0, "data": {}}
_lock = threading.Lock()


def load() -> dict:
    """Calibrages enregistrés {"<ia>|<modèle>|<rate|polish>": {...}} (relus au plus toutes les 60 s)."""
    with _lock:
        if time.time() - _cache["at"] < 60:
            return _cache["data"]
    data: dict = {}
    try:
        from .. import db
        from ..models import Setting
        with db.session() as s:
            row = s.get(Setting, KEY)
        data = json.loads(row.value) if row and row.value else {}
    except Exception as e:  # noqa: BLE001
        log.warning("Calibrage des IA illisible : %s", e)
    with _lock:
        _cache.update(at=time.time(), data=data)
    return data


def save(data: dict) -> None:
    from .. import db
    from ..models import Setting, now
    with db.session() as s:
        row = s.get(Setting, KEY) or Setting(key=KEY)
        row.value, row.updated_at = json.dumps(data, ensure_ascii=False, sort_keys=True), now()
        s.add(row)
        s.commit()
    with _lock:
        _cache.update(at=time.time(), data=data)


def _entry(who: str, kind: str) -> dict | None:
    data = load()
    return data.get(f"{who}|{kind}") or (data.get(f"{who}|rate") if kind != "rate" else None)


def default_shift(kind: str) -> float | None:
    """Décalage d'une IA en ligne pas encore calibrée : la médiane de ceux des IA en ligne déjà mesurées (qu'elles
    distinguent ou non nos bons Shorts), None s'il n'y en a aucune. L'IA du serveur n'entre pas dans la médiane :
    elle note bien plus haut (18/12 : relecture 7,3 contre 3,7 à 4,7 pour les IA en ligne), son décalage de +0,7
    appliqué aux IA en ligne recalait tout (95 clips le 18/12, « 7,9 puis 4,2 »)."""
    data = load()
    shifts = [float(v["shift"]) for k, v in data.items()
              if k.endswith(f"|{kind}") and not v.get("blind") and not k.startswith(("ollama|", "tower|"))]
    if not shifts and kind != "rate":
        return default_shift("rate")
    return statistics.median(shifts) if shifts else None


def adjust(who: str, kind: str, raw: float) -> float:
    """Note brute d'une IA → note sur notre échelle. Pas encore calibrée : décalage médian des autres IA.
    Inchangée si aucune IA n'est calibrée, ou si c'est 0 (pub)."""
    if not who or raw <= 0 or not get_settings().llm_calib:
        return raw
    c = _entry(who, kind)
    shift = float(c["shift"]) if c else default_shift(kind)
    if shift is None:
        return raw
    return round(min(10.0, max(1.0, raw + shift)), 1)


def usable(who: str, kind: str = "rate") -> bool:
    """Cette IA en ligne peut-elle noter (kind="rate") ou relire ("polish") les clips ? Non si son calibrage montre
    qu'elle ne distingue pas nos bons Shorts des mauvais ET qu'une autre IA les distingue. Si aucune ne les
    distingue (18/12 : aucune pour la note), toutes notent, chacune sur notre échelle : sinon tout retombait sur
    l'IA du serveur, bien plus lente. Une IA qui prend nos Shorts pour de la pub (blind) ne note jamais. Une IA pas
    encore calibrée attend quand d'autres le sont : LLM.kiwi jugeait la production avec tout son quota, et son
    calibrage, reporté 72 fois faute de quota, ne l'a jamais écartée."""
    if who in WORTHLESS:
        return False
    if not get_settings().llm_calib:
        return True
    data = load()
    if (data.get(f"{who}|rate") or {}).get("blind"):
        return False
    c = data.get(f"{who}|{kind}")
    if not c:
        return sum(k.endswith(f"|{kind}") and not k.startswith(("ollama|", "tower|")) for k in data) < MIN_CALIBRATED
    if c.get("ok", True):
        return True
    return not any(v.get("ok", True) for k, v in data.items() if k.endswith(f"|{kind}"))


def excluded(who: str, kind: str = "rate") -> bool:
    return not usable(who, kind)


def calibrated(who: str, kind: str) -> bool:
    """La note de cette IA pour cette consigne est-elle sur notre échelle (calibrage à elle, ou décalage médian
    d'IA calibrées) ? Sans ça, une relecture du petit modèle local (médiane 5,5 contre 7,4 à la 1re lecture le
    18/12) recalait 3 clips sur 4 en faisant la moyenne de deux échelles différentes."""
    if not who or not get_settings().llm_calib:
        return True  # calibrage coupé (ou IA inconnue) : notes brutes, comme avant le calibrage
    return f"{who}|{kind}" in load() or default_shift(kind) is not None


def has_veto(who: str, kind: str = "polish") -> bool:
    """La relecture de cette IA peut-elle recaler un clip bien noté ? Non si elle est hors échelle, ou si son
    calibrage montre qu'elle ne distingue pas nos meilleurs Shorts des pires (23/12 : l'IA du serveur, 7,05 contre
    7,0, recalait 31 moments sur 35, au hasard). Le clip doit toujours atteindre PUBLISH_MIN_LLM à la 1re lecture."""
    c = load().get(f"{who}|{kind}") if get_settings().llm_calib else None
    return calibrated(who, kind) and (c is None or bool(c.get("ok", True)))


# ---------- Jeu de référence : nos Shorts GTA publiés, les plus vus et les moins vus ----------

def _ass_lines(path: Path) -> list[tuple[float, str]]:
    """Sous-titres d'un clip : [(début en s, texte)] dans l'ordre."""
    out = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10:
            continue
        h, m, sec = parts[1].strip().split(":")
        text = re.sub(r"\{[^}]*\}", "", parts[9]).replace("\\N", " ").strip()
        if text:
            out.append((int(h) * 3600 + int(m) * 60 + float(sec), text))
    out.sort()
    # les sous-titres « karaoké » répètent la même phrase mot à mot : on garde chaque texte une fois
    seen, uniq = set(), []
    for t, text in out:
        if text not in seen:
            seen.add(text)
            uniq.append((t, text))
    return uniq


REF_VERSION = 2  # jeu de référence changé (18/12) : les calibrages faits avec l'ancien sont refaits


def _relative(rows: list[tuple[int, object, int]], days: float = 3) -> dict[int, float]:
    """{clip: vues / médiane des vues des Shorts publiés à ±days jours}. Les vues baissent avec le temps (la hype
    GTA 6 retombe) : un Short à 300 vues le 15/12 vaut un Short à 700 vues le 01/12. Sans ce rapport, le jeu des
    « pires » se remplissait de vieux Shorts de la chaîne naissante."""
    out = {}
    for cid, at, views in rows:
        near = [v for _, a, v in rows if abs((a - at).total_seconds()) <= days * 86400]
        med = statistics.median(near) if near else 0
        out[cid] = views / max(1.0, med)
    return out


def reference(n: int | None = None, min_age_days: float = 2) -> tuple[list[dict], list[dict]]:
    """(meilleurs, pires) : n Shorts GTA YouTube publiés depuis au moins min_age_days, avec leurs sous-titres.

    18/12 : les « pires » étaient surtout la rafale de 98 Shorts du 18/11 (2 à 23 vues, chaîne naissante) : pas
    mauvais par leur contenu, aucune IA ne pouvait les distinguer (Cerebras : 4,35 contre 4,30), toutes étaient
    déclarées aveugles et la notation retombait sur le petit modèle local non calibré. Désormais : Shorts publiés
    depuis LEARN_SINCE, hors rafales (moins de BURST_MINUTES après le précédent), classés par vues RELATIVES à
    leur période (voir _relative)."""
    from datetime import datetime
    from sqlalchemy import text as sql
    from .. import db, learning
    cfg = get_settings()
    n = n or cfg.llm_calib_n
    q = sql("""select p.clip_id as cid, min(p.published_at) as at, max(s.views) as views
               from post p join poststat s on s.post_id = p.id
               where p.platform = 'youtube' and p.status = 'published'
                 and p.published_at <= datetime('now', :age)
               group by p.clip_id""")
    # toutes les publications YouTube, pour repérer les rafales
    qall = sql("select published_at from post where platform = 'youtube' and status = 'published' "
               "and published_at is not null order by published_at")
    try:
        since = datetime.fromisoformat(cfg.learn_since) if cfg.learn_since else None
    except ValueError:
        since = None

    def as_dt(v):
        return v if isinstance(v, datetime) else datetime.fromisoformat(str(v))

    items, rows = [], []
    with db.session() as s:
        stamps = [as_dt(r[0]) for r in s.execute(qall).all()]
        for cid, at, views in s.execute(q, {"age": f"-{max(1.0, min_age_days)} days"}).all():
            at = as_dt(at)
            if since and at < since:
                continue
            k = stamps.index(at) if at in stamps else -1
            if k > 0 and learning.is_burst((at - stamps[k - 1]).total_seconds() / 60):
                continue  # noyé dans une rafale : ses vues ne disent rien du clip lui-même
            clip = s.execute(sql("select c.path, c.title, v.title from clip c join video v on v.id = c.video_id "
                                 "where c.id = :id"), {"id": cid}).first()
            if not clip or not clip[0]:
                continue
            path, title, vtitle = clip
            if not re.search(r"gta", vtitle or "", re.I):
                continue
            ass = Path(path).with_suffix(".ass")
            if not ass.exists():
                continue
            lines = _ass_lines(ass)
            if sum(len(t.split()) for _, t in lines) < 30:
                continue
            info = s.execute(sql("select data from clipinfo where clip_id = :id"), {"id": cid}).first()
            hook = (json.loads(info[0]).get("hook", "") if info and info[0] else "")
            rows.append((cid, at, int(views or 0)))
            items.append({"clip": cid, "views": int(views or 0), "title": re.sub(r"\s*\(\d+/\d+\)$", "", title or ""),
                          "video_title": vtitle or "", "lines": lines, "hook": hook})
    rel = _relative(rows)
    for it in items:
        it["rel"] = round(rel.get(it["clip"], 0.0), 3)
    items.sort(key=lambda x: (-x["rel"], -x["views"]))
    if len(items) < 2 * n:
        n = len(items) // 2
    return items[:n], (items[-n:] if n else [])


# ---------- Mesure ----------

def judges() -> list[str]:
    """IA à calibrer, désignées comme dans llm.forced() : fournisseurs en ligne configurés, puis l'IA locale."""
    from . import cloud
    out = [p.name for p in cloud.providers() if not cloud.reserved(p.name)]
    s = get_settings()
    if s.llm_calib_local and s.ollama_url:
        out.append("local")
    return out


def _note(item: dict, kind: str, guidance: str) -> tuple[float, str] | None:
    """(note brute, IA qui a répondu) pour un Short de référence, avec la même consigne qu'en production. Note 0 :
    l'IA y voit une pub (jusqu'au 22/12, compté comme « pas de réponse » : une IA qui voit de la pub partout
    n'était donc jamais calibrée, et continuait à noter)."""
    from . import llm
    s = get_settings()
    if kind == "rate":
        t0 = item["lines"][0][0]
        ask = "\n".join(f"[{k + 1}] ({t - t0:.0f} s) {text}" for k, (t, text) in enumerate(item["lines"]))
        from .. import learning
        cut = {"a": 1, "b": len(item["lines"]), "lo": round(s.clip_min), "hi": round(learning.max_len())}
        out = llm.rate(ask, item["video_title"], "ollama", guidance, cut=cut, calibrated=False)
    else:
        text = " ".join(t for _, t in item["lines"])
        out = llm.polish(text, item["title"], item["hook"], guidance, calibrated=False)
    who = llm.last_judge()
    return (float(out[0]), who) if out and who else None


PARTIAL = "judge_calibration_partial"


def _load_partial() -> dict:
    """Notes déjà obtenues d'un calibrage interrompu {"<ia>|<modèle>|<kind>": {"top": {clip: note}, "flop": …}}.
    Gardées LLM_CALIB_DAYS jours : un quota épuisé ou l'IA du serveur occupée par la production ne fait plus tout
    recommencer (17/12 : calibrage de l'IA du serveur abandonné après 1 h 30, à refaire de zéro)."""
    try:
        from .. import db
        from ..models import Setting
        with db.session() as s:
            row = s.get(Setting, PARTIAL)
        data = json.loads(row.value) if row and row.value else {}
    except Exception as e:  # noqa: BLE001
        log.warning("Calibrage en cours illisible : %s", e)
        return {}
    old = time.time() - get_settings().llm_calib_days * 86400
    return {k: v for k, v in data.items() if v.get("at", 0) >= old}


def _save_partial(data: dict) -> None:
    from .. import db
    from ..models import Setting, now
    with db.session() as s:
        row = s.get(Setting, PARTIAL) or Setting(key=PARTIAL)
        row.value, row.updated_at = json.dumps(data, ensure_ascii=False, sort_keys=True), now()
        s.add(row)
        s.commit()


def measure(judge: str, top: list[dict], flop: list[dict], stop=None) -> dict[str, dict]:
    """Notes de l'IA `judge` sur les deux groupes, pour chaque consigne : {"<ia>|<modèle>|<kind>": stats}.
    {} si la mesure est interrompue (quota, surcharge, trop lent) : les notes déjà obtenues sont gardées et la
    mesure reprend là où elle s'est arrêtée au passage suivant."""
    from .. import learning
    from . import cloud, llm
    s = get_settings()
    guidance = learning.guidance(learning.current())
    wait = stop.wait if stop is not None else time.sleep
    deadline = time.time() + (s.llm_calib_budget_local if judge == "local" else s.llm_calib_budget)
    family = "ollama|" if judge == "local" else f"{judge}|"  # l'IA du serveur peut répondre avec son petit modèle
    part = _load_partial()

    def done(kind: str, group: str, cid: int) -> bool:
        return any(str(cid) in v.get(group, {}) for k, v in part.items()
                   if k.startswith(family) and k.endswith(f"|{kind}"))

    total = 2 * len(KINDS) * len(top)
    for kind in KINDS:
        for group, items in (("top", top), ("flop", flop)):
            for item in items:
                if stop is not None and stop.is_set():
                    return {}
                if done(kind, group, item["clip"]):
                    continue
                res = None
                for _ in range(s.llm_calib_tries):
                    paused = cloud._state(judge).pause_until - time.time() if judge != "local" else 0
                    if paused > s.llm_calib_max_wait or time.time() > deadline:
                        have = sum(len(v.get("top", {})) + len(v.get("flop", {}))
                                   for k, v in part.items() if k.startswith(family))
                        # quota épuisé, IA surchargée ou trop lente : la suite au prochain passage (1 h)
                        log.info("Calibrage de %s reporté (%s), %d/%d notes déjà obtenues", judge,
                                 f"IA en pause {paused / 60:.0f} min" if paused > 0 else "trop lent", have, total)
                        return {}
                    if paused > 0:
                        wait(paused + 1)
                    with llm.forced(judge):
                        try:
                            res = _note(item, kind, guidance)
                        except Exception as e:  # noqa: BLE001
                            log.info("Calibrage %s : %s", judge, e)
                    if res:
                        break
                    if not (judge != "local" and cloud._state(judge).pause_until > time.time()):
                        wait(s.llm_calib_retry_wait)
                if res:
                    entry = part.setdefault(f"{res[1]}|{kind}", {"top": {}, "flop": {}})
                    entry[group][str(item["clip"])] = res[0]
                    entry["at"] = time.time()
                    _save_partial(part)
    ids = {"top": {str(it["clip"]) for it in top}, "flop": {str(it["clip"]) for it in flop}}
    out = {}
    for key, v in part.items():
        if not key.startswith(family):
            continue
        g = {grp: [n for cid, n in v.get(grp, {}).items() if cid in ids[grp]] for grp in ("top", "flop")}
        if min(len(g["top"]), len(g["flop"])) < max(3, len(top) // 2):
            log.info("Calibrage %s : trop peu de réponses (%d / %d)", key, len(g["top"]), len(g["flop"]))
            continue
        seen = g["top"] + g["flop"]
        pub = sum(n <= 0 for n in seen) / len(seen)
        if pub > MAX_PUB:
            log.warning("Calibrage %s : prend %.0f %% de nos Shorts pour de la pub, ne notera plus les clips", key, pub * 100)
            out[key] = {"shift": 0.0, "top": 0.0, "flop": 0.0, "gap": 0.0, "ok": False, "blind": True, "pub": round(pub, 2),
                        "n": [len(g["top"]), len(g["flop"])], "at": time.time(), "ref": REF_VERSION}
            continue
        mt, mf = statistics.median(g["top"]), statistics.median(g["flop"])
        out[key] = {"shift": round(s.llm_calib_target - mt, 2), "top": round(mt, 2), "flop": round(mf, 2),
                    "gap": round(mt - mf, 2), "ok": mt - mf >= s.llm_calib_min_gap,
                    "n": [len(g["top"]), len(g["flop"])], "at": time.time(), "ref": REF_VERSION}
    # mesure complète : on repart de zéro au prochain calibrage
    _save_partial({k: v for k, v in part.items() if not k.startswith(family)})
    return out


def stale(who_prefix: str, data: dict) -> bool:
    """Pas de calibrage pour cette IA (ou ce modèle), ou plus vieux que LLM_CALIB_DAYS."""
    days = get_settings().llm_calib_days
    found = [v for k, v in data.items() if k.startswith(who_prefix + "|")]
    if any(v.get("ref", 1) != REF_VERSION for v in found):
        return True  # mesuré sur l'ancien jeu de référence
    return not found or min(v.get("at", 0) for v in found) < time.time() - days * 86400


def current_model(judge: str) -> str:
    """Préfixe « ia|modèle » qu'aura l'IA `judge` (pour savoir si elle est déjà calibrée)."""
    from . import cloud, llm
    if judge == "local":
        return f"ollama|{llm.rate_model() or get_settings().ollama_model}"
    p = next((p for p in cloud.providers() if p.name == judge), None)
    if p is None:
        return ""
    try:
        return f"{p.name}|{cloud._model(p, 20)}"
    except Exception:  # noqa: BLE001
        return ""


def run(stop=None, force: bool = False) -> str:
    """Calibre les IA pas encore calibrées (ou depuis trop longtemps). Renvoie un résumé."""
    s = get_settings()
    if not s.llm_calib:
        return "calibrage désactivé"
    top, flop = reference()
    if len(top) < 6:
        return f"pas assez de Shorts publiés avec sous-titres ({len(top) + len(flop)})"
    data = dict(load())
    lines = []
    for judge in judges():
        prefix = current_model(judge)
        if not prefix or (not force and not stale(prefix, data)):
            continue
        log.info("Calibrage de l'IA %s : %d meilleurs Shorts (%d à %d vues) contre %d pires (%d à %d vues)",
                 prefix, len(top), min(t["views"] for t in top), max(t["views"] for t in top), len(flop),
                 min(t["views"] for t in flop), max(t["views"] for t in flop))
        res = measure(judge, top, flop, stop)
        if not res:
            continue
        data.update(res)
        save(data)
        for k, v in sorted(res.items()):
            use = "note les clips" if v["ok"] else "ne note plus les clips (ne distingue pas les bons des mauvais)"
            lines.append(f"{k} : meilleurs {v['top']:g} / pires {v['flop']:g} → {v['shift']:+g} ; {use}")
            log.info("Calibrage %s", lines[-1])
    return "\n".join(lines) or "rien à recalibrer"


def summary() -> list[dict]:
    """Calibrages en cours, pour le diagnostic et le tableau de bord."""
    return [{"key": k, **v} for k, v in sorted(load().items())]
