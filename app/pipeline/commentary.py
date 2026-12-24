"""Voix qui raconte et commente la scène, sur une part des clips (COMMENT_SHARE, 1 sur 4 par défaut).

Pourquoi : YouTube n'accepte les extraits d'autres créateurs dans son programme de rémunération que s'ils portent un
récit ou un commentaire ajouté (« contenu réutilisé » sinon). Essai décidé le 22/12 ; les vues avec et sans voix se
comparent sur la page Stats (réglage « comment », jamais généralisé tout seul).

L'IA écrit 3 phrases courtes à partir de ce qui est dit : la situation, une réaction au milieu, un avis à la fin. Une
phrase qui cite un nom ou un chiffre absent de l'extrait, ou qui recopie notre consigne, est jetée (22/12 : le premier
clip commenté disait « qui joue et dans quelle situation il est »). Une autre IA relit ensuite chaque phrase : fausse,
vague ou sans rapport, elle n'est pas lue. Sans relecture, pas de voix. La transcription ne dit pas qui parle : quand
des personnages du jeu dialoguent, pas de voix (24/12 : une phrase de Lucia attribuée au streamer). La voix se pose là où le streamer parle le moins,
le son du live baisse dessous et ses sous-titres laissent la place à ceux de la voix."""
from __future__ import annotations

import logging
import random
import re
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import get_settings
from . import cloud, engage, highlights, llm, subtitles

log = logging.getLogger(__name__)

MIN_TOTAL = 20.0  # s : clip trop court pour être commenté
MAX_VOICE = 0.4  # part du clip couverte par la voix au plus
LEVEL = 0.2  # volume moyen visé de la voix : au niveau du live (-14 à -15 LUFS) après le traitement « studio »
COPY = 5  # mots de suite identiques à ceux du streamer (ou de la consigne) = phrase recopiée
TRIES = 2  # IA essayées pour écrire le commentaire
MIN_NOTE = 7  # note minimum d'une phrase à la relecture par une autre IA
RULES = 2  # version de ces règles, gardée avec le clip : une voix écrite avec d'anciennes règles ne part pas (curate.reason)
CAST = re.compile(r"\b(?:lucia|jason)\b", re.I)  # personnages du jeu : leurs dialogues se confondent avec le streamer
# physique, origine, santé ou vie privée : on ne commente jamais la personne
PERSONAL = re.compile(r"\b(?:apparence|physique|physiquement|semblable à|ressembl\w+|indien\w*|arabe\w*|asiati\w+|"
                      r"africain\w*|chinois\w*|gitan\w*|origines?|gross?e?s?|maigres?|moches?|poids|malad\w+|enceinte)\b", re.I)
KNOWN = "gta 6 vi grand theft auto rockstar vice city leonida lucia jason playstation xbox twitch youtube"


@dataclass
class Line:
    wav: Path
    start: float  # en temps du clip monté
    end: float
    words: list[dict]  # [{start, end, word}] en temps du clip monté
    text: str
    by: str = ""  # IA qui l'a écrite


def _plain(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _copies(line: str, source: str) -> bool:
    """COPY mots de suite de la phrase se trouvent dans `source`."""
    ours, theirs = _plain(line), f" {' '.join(_plain(source))} "
    return any(f" {' '.join(ours[i:i + COPY])} " in theirs for i in range(len(ours) - COPY + 1))


def wanted(group: str) -> bool:
    """Tirage stable par moment : ses versions YouTube et TikTok ont toutes les deux la voix, ou aucune, et un
    montage repris après un redémarrage garde le même choix."""
    return random.Random(f"{group}-voix").random() < get_settings().comment_share


PARROT = "recopie la consigne"


def problem(line: str, said: str, context: str) -> str:
    """Pourquoi cette phrase ne doit pas être lue ("" = correcte). said : ce qui est dit ; context : titre, nom."""
    n = len(line.split())
    if not 4 <= n <= 24:
        return "longueur"
    if engage.bad_title(line) or engage.looks_english(line) or re.search(r"[#@{}\[\]<>]|https?:", line):
        return "texte"
    if _copies(line, llm.COMMENT):
        return PARROT
    if _copies(line, said):
        return "recopie le streamer"
    if re.search(r"\b(?:tu|te|toi|ton|ta|tes)\b|\bt['’]", line, re.I):
        return "parle à quelqu'un"  # la voix raconte le streamer à la 3e personne
    if PERSONAL.search(line):
        return "parle de la personne"
    known = set(engage.words(f"{said} {context} {KNOWN}"))
    if any(d not in known for d in re.findall(r"\d+", line)):
        return "chiffre inventé"
    for sentence in re.split(r"[.!?…:]\s+", line):
        for w in sentence.split()[1:]:
            core = re.sub(r"^\W*(?:[ldjmtsnc]|qu)['’]", "", w, flags=re.I).strip(".,;:!?…«»\"'()")
            if core[:1].isupper() and not set(engage.words(core)) <= known:
                return f"nom inconnu ({core})"
    return ""


def _checked(data: dict, text: str, title: str, streamer: str, writer: str) -> dict[str, str]:
    """Phrases du commentaire bonnes à lire, {} s'il n'y a pas au moins l'intro et une autre."""
    out = {}
    for k in ("intro", "milieu", "fin"):
        line = re.sub(r"\s+", " ", str(data.get(k) or "")).strip(" «»\"")
        why = problem(line, text, f"{title} {streamer}") if line else "vide"
        if why:
            log.info("Commentaire (%s) : phrase « %s » écartée (%s) : %s", writer, k, why, line[:120])
            if why == PARROT:
                cloud.distrust(writer, PARROT)
        else:
            out[k] = line
    if "intro" not in out or len(out) < 2:  # une phrase seule n'est pas un commentaire
        return {}
    notes = llm.check_commentary(text, streamer, out, skip={writer.split("|")[0]})
    for k in list(out):
        if notes.get(k, 0) < MIN_NOTE:
            log.info("Commentaire (%s) : phrase « %s » écartée à la relecture (%s, note %s) : %s", writer, k,
                     llm.last_judge() or "pas de réponse", notes.get(k, "absente"), out.pop(k)[:120])
    return out if "intro" in out and len(out) >= 2 else {}


def write(segments: list[dict], a: float, b: float, title: str, streamer: str
          ) -> tuple[dict[str, str], float | None, str]:
    """({"intro", "milieu", "fin"} vérifiés, instant de la source après lequel réagir, IA qui a écrit).
    ({}, None, "") si rien de bon."""
    said = [s for s in segments if a <= (s["start"] + s["end"]) / 2 <= b and s.get("text", "").strip()]
    if not said:
        return {}, None, ""
    text = " ".join(s["text"].strip() for s in said)
    if CAST.search(f"{title} {text}"):
        log.info("Pas de voix : dialogue du jeu possible, impossible de savoir qui parle")
        return {}, None, ""
    numbered = "\n".join(f"[{i}] ({s['start'] - a:.0f} s) {s['text'].strip()}" for i, s in enumerate(said, 1))
    out, data, skip, writer = {}, {}, set(), ""
    for _ in range(TRIES):
        data = llm.commentary(numbered, title, streamer, skip=skip)
        writer = llm.last_judge()
        out = _checked(data, text, title, streamer, writer)
        if out or not data:
            break
        skip.add(writer.split("|")[0])  # une autre IA essaie
    if not out:
        return {}, None, ""
    try:
        n = min(max(1, int(data.get("apres"))), len(said))
    except (TypeError, ValueError):
        n = (len(said) + 1) // 2
    return out, float(said[n - 1]["end"]), writer


def _level(wav: Path) -> None:
    """Même volume pour toutes les phrases, quelle que soit la voix."""
    with wave.open(str(wav), "rb") as f:
        params, pcm = f.getparams(), np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    peak = float(np.abs(pcm).max()) if pcm.size else 0.0
    if peak < 1e-4:
        raise RuntimeError("voix muette")
    rms = float(np.sqrt(np.mean(np.square(pcm[np.abs(pcm) > 0.02 * peak]))))
    pcm = np.clip(pcm * min(LEVEL / rms, 0.95 / peak), -1, 1)
    with wave.open(str(wav), "wb") as f:
        f.setparams(params)
        f.writeframes((pcm * 32767).astype(np.int16).tobytes())


def place(dur: float, lo: float, hi: float, words: list[dict], avoid: tuple[float, float] | None = None) -> float | None:
    """Départ entre lo et hi qui couvre le moins de paroles du streamer (et pas le moment fort), None si impossible."""
    if hi < lo:
        return None
    best, cost = None, 1e9
    for t in np.arange(lo, hi + 0.01, 0.25):
        over = sum(max(0.0, min(t + dur, w["end"]) - max(t, w["start"])) for w in words)
        if avoid:
            over += 3 * max(0.0, min(t + dur, avoid[1]) - max(t, avoid[0]))
        if over < cost - 0.05:
            best, cost = float(t), over
    return best


def build(segments: list[dict], a: float, b: float, teaser: tuple[float, float] | None, body: list[tuple[float, float]],
          title: str, streamer: str, peak: float | None, out: Path, speak=None) -> list[Line]:
    """Écrit, lit et place le commentaire du clip monté `out`. [] si ce clip ne peut pas être commenté."""
    s = get_settings()
    pieces = ([teaser] if teaser else []) + list(body)
    total = sum(y - x for x, y in pieces)
    if total < MIN_TOTAL:
        return []
    lines, after, writer = write(segments, a, b, title, streamer)
    if not lines:
        return []
    if speak is None:
        from ..news.tts import speak
    read = {}
    for k, text in lines.items():
        wav = out.with_name(f"{out.stem}_voix_{k}.wav")
        spoken = speak([text], wav, speed=s.comment_speed, voice=s.comment_voice, gap=0)
        _level(wav)
        read[k] = (wav, spoken[-1].end, spoken[0].words, text)
    if sum(r[1] for r in read.values()) > MAX_VOICE * total:
        read.pop("milieu", None)
    if len(read) < 2 or sum(r[1] for r in read.values()) > MAX_VOICE * total:
        log.info("Commentaire trop long pour un clip de %.0f s : pas de voix", total)
        clean(out)
        return []
    words = [w for ws in subtitles.words_in_pieces(segments, pieces) for w in ws]
    offset = teaser[1] - teaser[0] if teaser else 0.0
    at = lambda t: None if t is None or (x := highlights.out_time(body, t)) is None else offset + x  # noqa: E731
    top = at(peak)
    strong = (top - 1.5, top + 2.0) if top is not None else None
    end = {k: r[1] for k, r in read.items()}
    placed: dict[str, float] = {}
    t = place(end["intro"], 0.15, 1.65, words)
    placed["intro"] = 0.15 if t is None else t
    free = placed["intro"] + end["intro"] + 1.5
    last = total - end["fin"] - 0.3 if "fin" in end else total - 1.0
    if "fin" in end and (t := place(end["fin"], max(free, last - 5), last, words, strong)) is not None:
        placed["fin"] = last = t
    if "milieu" in end:
        lo = max(free, at(after) if at(after) is not None else total * 0.45)
        t = place(end["milieu"], lo, min(lo + 6, last - 1.5 - end["milieu"]), words, strong)
        if t is not None:
            placed["milieu"] = t
    if len(placed) < 2:
        clean(out)
        return []
    res = []
    for k in sorted(placed, key=placed.get):
        wav, dur, ws, text = read[k]
        t = round(placed[k], 2)
        res.append(Line(wav, t, round(t + dur, 2),
                        [{"start": w["start"] + t, "end": w["end"] + t, "word": w["word"]} for w in ws], text, writer))
    log.info("Clip commenté par %s : %s", writer, " / ".join(f"{x.start:.0f} s « {x.text} »" for x in res))
    return res


def clean(out: Path) -> None:
    """Fichiers son de la voix, inutiles une fois le clip monté."""
    for f in out.parent.glob(f"{out.stem}_voix_*.wav"):
        f.unlink(missing_ok=True)
