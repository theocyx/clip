"""Chaîne complète pour une vidéo téléchargée : transcription → moments → rendu des clips."""
from __future__ import annotations

import copy
import json
import logging
import random
import threading
import shutil
import time
import uuid
import io
import re
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sqlmodel import select

from .. import db, experiments, learning
from ..config import get_settings
from ..models import Clip, ClipInfo, Post, Source, Video, now
from . import (budget, chat, commentary, dedupe, engage, facecam, highlights, hook, llm, media, render, sponsor,
               style, subtitles, transcribe)

log = logging.getLogger(__name__)
# Mis à vrai par le worker quand il s'arrête (mise à jour…) : le traitement s'interrompt proprement
# entre deux étapes et reprendra au redémarrage, sans refaire ce qui est déjà fait.
stopping = threading.Event()
Interrupted = transcribe.Interrupted


def stop_if_stopping() -> None:
    if stopping.is_set():
        raise Interrupted()


def set_status(video_id: int, status: str, **fields) -> Video:
    with db.session() as s:
        v = s.get(Video, video_id)
        v.status = status
        v.progress = 0.0
        v.updated_at = now()
        for k, val in fields.items():
            setattr(v, k, val)
        s.add(v)
        s.commit()
        return v


def set_progress(video_id: int, pct: float) -> None:
    """Enregistre l'avancement (0-100) de l'étape en cours, sans changer le statut."""
    with db.session() as s:
        v = s.get(Video, video_id)
        if v is None:
            return
        v.progress = round(max(0.0, min(100.0, pct)), 1)
        s.add(v)
        s.commit()


class Progress:
    """Rappel d'avancement qui n'écrit en base qu'au plus toutes les `every` secondes (ou à 100 %)."""

    def __init__(self, video_id: int, every: float = 3.0):
        self.video_id, self.every = video_id, every
        self.last_t, self.last_pct = -1e9, -1.0

    def __call__(self, pct: float) -> None:
        t = time.monotonic()
        if pct >= 100 or (t - self.last_t >= self.every and abs(pct - self.last_pct) >= 0.5):
            self.last_t, self.last_pct = t, pct
            try:
                set_progress(self.video_id, pct)
            except Exception as e:  # l'affichage de l'avancement ne doit jamais bloquer le traitement
                log.debug("Avancement non enregistré : %s", e)


def stop_if_skipped(video_id: int) -> None:
    """Arrête le traitement si la vidéo a été ignorée entre-temps."""
    from .sources import Cancelled
    with db.session() as s:
        v = s.get(Video, video_id)
        if v is None or v.status == "skipped":
            raise Cancelled()


def video_dir(video_id: int) -> Path:
    return get_settings().videos_dir / str(video_id)


def clip_count(duration: float) -> int:
    s = get_settings()
    return max(1, min(s.clips_max_per_video, round(s.clips_per_video * duration / 3600)))


def fallback_title(text: str) -> str:
    text = text.strip()
    return (text[:67] + "…") if len(text) > 70 else text


def render_hook_png(text: str, out: Path) -> str:
    """Accroche avec emojis en image ; "" si impossible (repli sur l'accroche ASS sans emoji)."""
    png = out.parent / f"{out.stem}_hook.png"
    try:
        return str(png.resolve()) if hook.render_png(text, get_settings().font_name, png) else ""
    except Exception as e:
        log.warning("Accroche en image impossible (%s), repli sans emoji.", e)
        return ""


def streamer_name(video: Video) -> str:
    """Nom du streamer de la source (cité dans les titres et accroches), "" si inconnu."""
    if not video.source_id:
        return ""
    try:
        with db.session() as s:
            src = s.get(Source, video.source_id)
        return (src.name or "").strip() if src else ""
    except Exception:
        return ""


def pick_layout(src: Path, start: float, end: float):
    """Zone de la facecam pour le format split, ou None pour le format classique."""
    s = get_settings()
    mode = (s.layout or "auto").lower()
    if mode in ("classic", "classique", "blur"):
        return None
    aspect = 1080 / render.cam_height()
    cam = facecam.detect(src, start, end, aspect)
    if cam is None and mode == "split":
        log.info("Pas de facecam trouvée : format classique.")
    return cam


def use_teaser(tun: dict) -> bool:
    """Ouverture choc ou non : on suit ce que l'apprentissage a retenu, en gardant une part de clips
    de l'autre façon (EXPLORE) pour continuer à comparer."""
    s = get_settings()
    if not s.teaser or s.teaser_seconds <= 0:
        return False
    keep = 1 - s.explore if tun.get("teaser", True) else s.explore
    return random.random() < keep


def plan_opening(opening: str, segments: list[dict], m, begin: float, end: float):
    """(extrait d'ouverture, accroche réellement faite, texte de la question) pour l'accroche choisie.
    « pic » sans pic exploitable ou « question » sans question correcte : on revient au texte choc."""
    s = get_settings()
    if opening == "pic":
        tease = highlights.teaser(segments, m.features.get("peak"), begin, end, max(2.0, s.teaser_seconds))
        return (tease, "pic", "") if tease else (None, "titre", "")
    if opening == "question":
        q = engage.opening_question(m.hook or "", m.features.get("question", ""))
        return (None, "question", q) if q else (None, "titre", "")
    if opening == "zoom" and s.opening_zoom_seconds > 0:
        return None, "zoom", ""
    return None, "titre", ""


def opening_zoom(punch: list[tuple[float, float]] | None) -> list[tuple[float, float]]:
    """Zoom d'entrée sur les 1res secondes, ajouté au zoom de réaction (fenêtres qui se chevauchent fusionnées)."""
    first = (0.0, round(get_settings().opening_zoom_seconds, 2))
    out = [first]
    for a, b in sorted(punch or []):
        if a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def punch_windows(peak, body: list[tuple[float, float]], teaser=None) -> list[tuple[float, float]] | None:
    """Fenêtre de zoom (temps du clip final) sur la réaction au moment fort, None s'il n'est pas dans ce morceau."""
    if peak is None:
        return None
    t = highlights.out_time(body, peak)
    if t is None:
        return None
    total = sum(y - x for x, y in body)
    off = (teaser[1] - teaser[0]) if teaser else 0.0
    a, b = max(0.0, t - 0.2), min(total, t + 1.4)
    return [(round(off + a, 2), round(off + b, 2))] if b - a >= 0.5 else None


def check_duplicate(video: Video, m) -> bool:
    """Vrai si la scène a déjà un meilleur clip (autre streamer) : on ne crée pas celui-ci.

    Si ce clip est meilleur et que l'autre n'est pas encore publié, l'autre est retiré de la file."""
    text = m.features.get("dedupe_text", "")
    dups = dedupe.find(video.id, text, m.features.get("abs_start"), m.features.get("abs_end"))
    if not dups:
        return False
    better = next((d for d in dups if d.posted or d.score >= m.score), None)
    if better:
        log.info("Doublon ignoré (%.0f %% en commun avec la vidéo %d) : %s", better.similarity * 100,
                 better.video_id, m.title)
        return True
    for d in dups:
        n = dedupe.replace(d.group, m.title)
        log.info("Doublon : « %s » remplace un clip moins bon de la vidéo %d (%d envoi(s) annulé(s))",
                 m.title, d.video_id, n)
    return False


def audio_of(src: Path, work: Path) -> Path:
    """Son de la vidéo pour la transcription (extrait une seule fois, même par deux tâches en même temps)."""
    wav = work / "audio.wav"
    with transcribe.lock(wav):
        if not wav.exists():
            work.mkdir(parents=True, exist_ok=True)
            tmp = work / "audio.tmp.wav"
            media.extract_audio(src, tmp)
            if tmp.exists():
                tmp.replace(wav)
    return wav


def pretranscribe(video_id: int) -> bool:
    """Transcription à l'avance par la tour gaming seulement (pretranscribe_loop). Vrai si elle est finie."""
    with db.session() as ss:
        video = ss.get(Video, video_id)
    if video is None or not video.path or not Path(video.path).exists():
        return False
    work = video_dir(video_id)
    wav = audio_of(Path(video.path), work)
    return transcribe.transcribe(wav, work / "transcript.json", None, None, stopping.is_set, tower_only=True) is not None


def process(video_id: int) -> int:
    """Traite une vidéo dont le fichier est présent. Renvoie le nombre de clips créés."""
    s = get_settings()
    with db.session() as ss:
        video = ss.get(Video, video_id)
    src = Path(video.path)
    work = video_dir(video_id)
    dur = media.duration(src)

    set_status(video_id, "transcribing", duration=dur)
    wav = audio_of(src, work)
    segments = transcribe.transcribe(wav, work / "transcript.json", dur, Progress(video_id), stopping.is_set)

    stop_if_skipped(video_id)
    stop_if_stopping()
    saved = work / "analysis.json"
    work.mkdir(parents=True, exist_ok=True)
    if saved.exists():  # analyse déjà faite avant un redémarrage : on ne la refait pas
        moments = [highlights.Moment(**d) for d in json.loads(saved.read_text())]
        log.info("Analyse reprise depuis la sauvegarde (%d moment(s))", len(moments))
    else:
        moments = analyze(video, wav, segments, dur)
        tmp = saved.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(m) for m in moments], ensure_ascii=False, default=float))
        tmp.replace(saved)
    return render_moments(video, src, segments, moments)


def render_floor(tun: dict) -> float:
    """Note de l'IA minimum pour monter un clip : CLIP_MIN_LLM, relevée à 1 point sous le seuil de publication
    (PUBLISH_MIN_LLM ou le seuil appris des stats). Monter des clips qui ne partiront jamais coûte du temps, de la
    chaleur et du disque (le 26/11 : 161 clips montés pour une dizaine publiés par jour, des morceaux de live
    abandonnés faute de temps)."""
    s = get_settings()
    if s.clip_min_llm <= 0:
        return 0.0
    from .. import boost
    buzz = boost.min_llm()
    if buzz is not None:  # mode buzz : seuil appris ignoré, clips montés dès 1 point sous sa note
        return max(s.clip_min_llm, buzz - 1)
    publish = max(s.publish_min_llm, float(tun.get("min_llm") or 0)) if s.publish_min_llm > 0 else 0.0
    return max(s.clip_min_llm, publish - 1)


def recut_moment(m, moments: list, segments: list[dict], idx: list[int], choice: tuple[int, int],
                 min_len: float, max_len: float, total: float) -> str:
    """Applique le découpage choisi par l'IA (numéros de phrases de `idx`, à partir de 1). Renvoie le nouveau
    texte du clip, "" si le découpage est refusé (hors limites, ou empiète sur un autre moment)."""
    a, b = choice
    if b > len(idx):
        b = len(idx)
    if a > b:
        return ""
    bounds = highlights.recut(segments, idx[a - 1], idx[b - 1], min_len, max_len, total)
    if not bounds:
        return ""
    start, end = bounds
    if abs(start - m.start) < 1 and abs(end - m.end) < 1:
        return ""
    if any(o is not m and min(end, o.end) - max(start, o.start) > 5 for o in moments):
        return ""
    log.info("Découpage revu par l'IA : %.0f-%.0f s → %.0f-%.0f s", m.start, m.end, start, end)
    m.features["cut_before"] = [round(m.start, 1), round(m.end, 1)]
    m.start, m.end = start, end
    return highlights.text_between(segments, start, end)


REVIEW_EXTRA = 3  # moments relus en plus du nombre de clips voulus, par vidéo ou morceau de live
HOPELESS = 0.85  # valeur trop loin de la barre avant relecture (en part de la barre)


def pool_factor(s) -> int:
    """Candidats notés = N × clips voulus : plus quand une IA rapide (IA en ligne, tour gaming) répond.
    Seule une IA en ligne qui a le droit de NOTER compte : le 18/12, un fournisseur à quota minuscule ou écarté par
    le calibrage suffisait à prendre 6 candidats par clip, notés en fait par l'IA locale (~75 s chacun) ; l'Ollama
    du serveur tournait 24 h/24 et 80 morceaux de live par jour étaient abandonnés faute de temps."""
    if llm.api_ready("rate"):
        return max(s.llm_pool_factor_api, s.llm_pool_factor)
    return s.llm_pool_factor_tower if llm.tower_llm() else s.llm_pool_factor


def review(m, recent: list[str], guidance: str, ask: bool = True) -> tuple[str, bool]:
    """Relecture par l'IA AVANT le montage (la même que celle du tri avant l'envoi, qui ne la refera pas) :
    (raison du refus ou "", l'IA a répondu). ask=False : juste les notes déjà connues."""
    from .. import curate
    s, f = get_settings(), m.features
    answered = ask
    if ask and s.polish and s.polish_before_render and f.get("llm") is not None:
        first = curate.final_note(f)
        better = curate.polish(Clip(title=m.title), {**f, "hook": m.hook}, [t for t in recent if t != m.title], guidance)
        answered = better is not None
        if better:
            better.pop("hook")
            f.update(better)
            if f.get("polished_title"):
                recent[:] = [f["polished_title"] if t == m.title else t for t in recent]
                m.title = f["polished_title"]
            # le score du clip suit la note retenue (moyenne des 2 lectures)
            m.score = max(0.0, m.score + learning.current()["llm_mix"] * (curate.final_note(f) - first) / 10)
    return curate.note_reason(f, curate.base_min()), answered


def analyze(video: Video, wav: Path, segments: list[dict], dur: float) -> list:
    """Choisit et note les moments à découper."""
    s = get_settings()
    video_id = video.id
    set_status(video_id, "analyzing")
    progress = Progress(video_id)
    loud = media.loudness_per_second(wav)
    progress(10)
    n = clip_count(dur)
    which = llm.provider()
    use_llm = which != "none"
    # réglages appris des clips déjà publiés, avec une petite variation pour continuer à tester
    tun = learning.current()
    target = tun["clip_target"] * random.uniform(1 - s.duration_explore, 1 + s.duration_explore)
    max_len = learning.max_len()
    target = min(max(target, s.clip_min), max_len)
    guidance = learning.guidance(tun) if use_llm else ""
    banned = sponsor.excluded(video.key, segments, video_dir(video_id) / "sponsor.json")
    if banned:
        log.info("Passages sponsorisés exclus : %s", ", ".join(f"{a:.0f}-{b:.0f} s" for a, b in banned))
    talk = chat.activity(video_dir(video_id), len(loud), s.chat_delay) if s.chat_signal else None
    if talk is not None:
        log.info("Chat Twitch utilisé pour repérer les moments forts (%d réactions)", int(talk.sum()))
    moments = highlights.find_moments(
        loud, segments, count=n, target=target, min_len=s.clip_min, max_len=max_len,
        pool_factor=pool_factor(s) if use_llm else 2, weights=tun["weights"], exclude=banned,
        chat=talk, chat_weight=s.chat_weight,
    )
    if moments:
        hmax = max(m.score for m in moments)
        hmin = min(m.score for m in moments)
    progress(20)
    recent = engage.recent_titles()  # titres déjà publiés : chaque clip doit avoir le sien
    ctx_title = engage.clean_video_title(video.title)
    streamer = streamer_name(video)
    by: Counter = Counter()  # IA qui ont noté ce morceau
    for k, m in enumerate(moments):
        stop_if_stopping()
        if use_llm and by.total() >= n * pool_factor(s):
            # les IA en ligne sont tombées en pause en cours de route : l'IA du serveur (1 à 3 min par note) ne finit
            # pas toute la liste, les moments suivants ont les signaux les plus faibles (22/12 : 42 min de notation)
            log.info("Notation arrêtée à %d moment(s) sur %d : plus d'IA rapide", by.total(), len(moments))
            moments = moments[:k]
            break
        progress(20 + 80 * k / len(moments))
        text = highlights.text_between(segments, m.start, m.end)
        heur = (m.score - hmin) / (hmax - hmin) if hmax > hmin else 0.5
        if use_llm and len(text.split()) < s.min_words_to_rate:
            # presque rien de dit : l'IA ne peut pas juger, et un Short GTA muet ne marche pas → ni noté ni monté
            m.score = heur * 0.5
            m.features.update(mute=True, heur=round(heur, 3), llm=None, text=text[:400])
            continue
        cut = None
        ask = text
        if use_llm and s.llm_recut:
            idx, a, b = highlights.window(segments, m.start, m.end, s.recut_context)
            if idx:
                t0 = segments[idx[0]]["start"]
                ask = "\n".join(f"[{k + 1}] ({segments[i]['start'] - t0:.0f} s) {segments[i]['text'].strip()}"
                                for k, i in enumerate(idx))
                cut = {"a": a + 1, "b": b + 1, "lo": round(s.clip_min), "hi": round(max_len)}
        rated = llm.rate(ask, ctx_title, which, guidance, recent, streamer=streamer,
                         hint=highlights.signal_hint(m.features), cut=cut) if use_llm else None
        if use_llm:
            judge = llm.last_judge() if rated else ""
            by[judge or "sans réponse"] += 1
            m.features["rated_by"] = judge
        if rated and cut and len(rated) > 5 and rated[5]:
            text = recut_moment(m, moments, segments, idx, rated[5], s.clip_min, max_len, dur) or text
        if rated and rated[0] <= 0:
            log.info("L'IA y voit une pub / un passage sponsorisé : ignoré (%.0f-%.0f s)", m.start, m.end)
            m.score = -1.0
            continue
        bonus = highlights.signal_bonus(m.features, s.chat_note_bonus, s.spike_note_bonus) if rated else 0.0
        if rated:
            # rafale du chat / cris : points en plus sur la note de l'IA (seuils de montage et de publication)
            raw = rated[0]
            rated = (min(10.0, round(raw + bonus, 1)), *rated[1:])
            m.features.update(llm_raw=raw, signal_bonus=bonus)
            mix = tun["llm_mix"]
            m.score = (1 - mix) * heur + mix * rated[0] / 10
            # « X » des exemples remplacé par le vrai nom, exemple recopié écarté (repli plus bas)
            m.title, m.hook = engage.fill_name(rated[1], streamer), engage.fill_name(rated[2], streamer)
        else:
            m.score = heur
        m.title = engage.fix_title(m.title, video.title, recent, text, m.hook) or fallback_title(text) or video.title
        recent.insert(0, m.title)
        question = engage.clean_question(rated[3]) if rated and len(rated) > 3 else ""
        m.features["question"] = question or engage.fallback_question(text, m.title)
        m.features["quote"] = engage.pick_quote(rated[4] if rated and len(rated) > 4 else "", text)
        m.features["streamer"] = streamer
        m.features.update(heur=round(heur, 3), llm=rated[0] if rated else None, target=round(target, 1),
                          tuning_id=tun.get("tuning_id"), text=text[:400],
                          dedupe_text=text[:dedupe.TEXT_CHARS],
                          abs_start=dedupe.abs_time(video.created_at, video.is_live, m.start),
                          abs_end=dedupe.abs_time(video.created_at, video.is_live, m.end))
    if by:
        log.info("Notes données par : %s", ", ".join(f"{who} ({c})" for who, c in by.most_common()))
    kept, weak, floor = [], [], render_floor(tun)
    # valeurs des moments assez bons (et montés ou non), recalés à la relecture, battus par la file, jamais notés
    good, refused, late, unrated = [], 0, 0, 0
    to_beat, ai_ok = budget.bar(), True
    need_note = use_llm and not budget.queue_is_low()
    for m in sorted(moments, key=lambda m: -m.score):
        if len(kept) >= n or m.score < s.min_score or refused + late >= n + REVIEW_EXTRA:
            break
        if m.features.get("mute"):
            continue
        note = m.features.get("llm")
        if floor > 0 and note is not None and note < floor:
            weak.append(note)  # pas assez bon pour être publié : inutile de le monter (une vidéo médiocre peut donner 0 clip)
            continue
        if need_note and note is None:
            # l'IA n'a pas répondu : le signal seul (son, chat) vaut jusqu'à 1 et passait devant les moments bien notés
            unrated += 1
            continue
        stop_if_stopping()
        if budget.value(m.score, video.source_id) < to_beat * HOPELESS:
            late += 1  # même une très bonne relecture ne suffirait pas : pas de question à l'IA
            continue
        # l'IA n'a pas répondu : on n'insiste pas pour cette vidéo, le tri relira avant l'envoi
        why, ai_ok = review(m, recent, guidance, ask=ai_ok)
        if why:
            refused += 1
            continue
        worth = budget.value(m.score, video.source_id)
        if worth < to_beat:
            late += 1
            good.append((worth, False))
            continue
        if sponsor.on_screen(Path(video.path), m.start, m.end):  # « sponsorisé » écrit à l'écran
            continue
        m.features["sponsor_checked"] = True  # inutile de le relire au prochain démarrage (sponsor.purge_queue)
        good.append((worth, True))
        kept.append(m)
    budget.record(good)
    moments = kept
    if weak:
        log.info("%d moment(s) jugé(s) trop faibles par l'IA (< %g/10) : pas montés (notes : %s)", len(weak), floor,
                 ", ".join(f"{x:g}" for x in sorted(weak, reverse=True)))
    if refused or late or unrated:
        log.info("Pas montés : %d moment(s) recalé(s) à la relecture, %d moins bon(s) que ceux déjà en file (barre "
                 "%.2f), %d sans note de l'IA", refused, late, to_beat, unrated)
    if not moments:
        log.info("Vidéo « %s » : aucun moment assez bon, 0 clip", video.title)
    for m in moments:
        m.features["group"] = uuid.uuid4().hex[:10]
    return moments


# ---------- Habillage « magazine » (app/pipeline/style.py) ----------

@dataclass
class Dressing:
    extras: list = field(default_factory=list)  # cartes PNG [(chemin, y, début, fin)]
    title: bool = False  # titre d'ouverture dessiné (sinon accroche ASS de secours)
    source: str = ""
    source_from: float = 0.0
    sub_v: int = 540


def grab_frame(src: Path, t: float):
    """Image de la source à l'instant t (Pillow), None si impossible."""
    from PIL import Image

    try:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t):.2f}", "-i", str(src), "-frames:v", "1",
                              "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, timeout=60).stdout
        return Image.open(io.BytesIO(raw)).convert("RGB") if raw else None
    except Exception:
        return None


def cam_crop(frame, cam):
    if frame is None or cam is None:
        return None
    w, h = frame.size
    return frame.crop((int(cam.x * w), int(cam.y * h), int((cam.x + cam.w) * w), int((cam.y + cam.h) * h)))


def hide_cam(frame, cam):
    """Image du jeu avec la zone de la facecam très floutée (pour le fond des miniatures)."""
    if frame is None or cam is None:
        return frame
    from PIL import Image, ImageDraw, ImageFilter

    w, h = frame.size
    pad = round(0.02 * w)
    box = (int(cam.x * w) - pad, int(cam.y * h) - pad, int((cam.x + cam.w) * w) + pad, int((cam.y + cam.h) * h) + pad)
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(pad * 1.5))  # bords fondus : pas de rectangle visible
    return Image.composite(frame.filter(ImageFilter.GaussianBlur(round(0.03 * w))), frame, mask)


def video_source(video: Video) -> Source | None:
    if not video.source_id:
        return None
    try:
        with db.session() as s:
            return s.get(Source, video.source_id)
    except Exception:
        return None


def source_line(video_title: str, name: str) -> str:
    """« titre du live » (stream Untel) : petite ligne de source en haut du clip."""
    t = re.sub(r"#\w+|\[[^\]]*\]|\([^)]*\)|\b(live|en direct|stream)\b|\b\d+\s*h(eures?)?\b|[|•🔴]+", " ",
               hook.strip_emojis(video_title or ""), flags=re.I)
    t = re.sub(r"\s{2,}", " ", re.sub(r"([!?.])\1+", r"\1", t)).strip(" :,-–—!")
    if len(t) > 48:
        t = t[:47].rstrip(" ,;:-") + "…"
    out = [f"« {t} »"] if t else []
    if name:
        out.append(f"(stream {name})")
    return " ".join(out)


def handle_of(src: Source | None, name: str) -> tuple[str, str]:
    """(pseudo affiché, plateforme) pour la carte de crédit."""
    if src is None:
        return re.sub(r"\s+", "", name), ""
    if src.platform == "twitch":
        return chat.twitch_channel(src.url) or re.sub(r"\s+", "", name), "twitch"
    m = re.search(r"youtube\.com/@([\w.\-]+)", src.url or "")
    return (m.group(1) if m else re.sub(r"\s+", "", name)), "youtube"


def dressing(video: Video, src: Path, out: Path, m, cam, body: list[tuple[float, float]], teaser,
             hook_text: str, like_sub: bool = False) -> Dressing:
    """Titre d'ouverture, ligne de source, message du chat au moment fort et crédit de fin (style magazine).
    Chaque élément est facultatif : s'il échoue, le clip sort sans lui."""
    s = get_settings()
    d = Dressing(sub_v=render.cam_height() + 24 if cam is not None else 540)
    off = (teaser[1] - teaser[0]) if teaser else 0.0
    total = off + sum(b - a for a, b in body)
    name = streamer_name(video)
    tag = style.tag_for(m.title, m.features.get("text", ""), name)
    title_end = min(s.title_seconds, total)
    if hook_text and s.title_seconds > 0:
        png = out.parent / f"{out.stem}_title.png"
        try:
            if style.title_png(hook_text, tag, png, s.font_name):
                d.extras.append((str(png.resolve()), style.TITLE_Y, 0.0, title_end))
                d.title = True
        except Exception as e:
            log.warning("Titre d'ouverture impossible (%s), accroche simple.", e)
    if s.source_line:
        d.source, d.source_from = source_line(video.title, name), (title_end if d.title else 0.0)
    credit_from = total
    if s.credit_card and s.credit_streamer and name and total > s.credit_seconds + 8:
        try:
            source = video_source(video)
            handle, platform = handle_of(source, name)
            avatar = style.twitch_avatar(handle, s.data_dir / "avatars") if platform == "twitch" else None
            if avatar is None and cam is not None:  # photo prise sur la facecam
                avatar = cam_crop(grab_frame(src, body[-1][1] - 1.0), cam)
            png = out.parent / f"{out.stem}_credit.png"
            if style.credit_png(name, handle, platform, avatar, png, s.font_name):
                credit_from = total - s.credit_seconds
                d.extras.append((str(png.resolve()), 300 if cam is not None else 110, credit_from, total))
        except Exception as e:
            log.warning("Carte de crédit impossible : %s", e)
    peak = m.features.get("peak")
    if s.chat_card and peak is not None:
        try:
            tc = highlights.out_time(body, peak)
            t0 = max((tc if tc is not None else -1) + off, title_end + 0.3)
            t1 = min(t0 + 3.2, credit_from - 0.2)
            if tc is not None and t1 - t0 >= 2.0:
                # les spectateurs voient la scène quelques secondes après (latence) puis écrivent
                pick = style.pick_message(chat.messages(video_dir(video.id), peak + 2, peak + 14))
                if pick:
                    png = out.parent / f"{out.stem}_chat.png"
                    if style.chat_card_png(pick[0], pick[1], png, s.font_name):
                        d.extras.append((str(png.resolve()), 520 if cam is not None else 1400, t0, t1))
        except Exception as e:
            log.warning("Carte du chat impossible : %s", e)
    if like_sub:
        try:
            busy = [(e[2], e[3]) for e in d.extras[(1 if d.title else 0):]]
            end_max = min(credit_from, total - (s.end_seconds + 0.5)) - 0.3
            win = style.like_sub_window(total, title_end + 0.5, end_max, busy, s.like_sub_seconds, s.like_sub_at)
            if win:
                png = out.parent / f"{out.stem}_likesub.png"
                if style.like_sub_png(png, s.font_name):
                    d.extras.append((str(png.resolve()), 300 if cam is not None else 1400, *win))
        except Exception as e:
            log.warning("Rappel like / abonnement impossible : %s", e)
    return d


def make_thumbnail(video: Video, src: Path, out: Path, m, cam, text: str, a: float, b: float) -> tuple[str, str]:
    """Miniatures dessinées du Short (style magazine) : (verticale 1080x1920, 16:9 1280x720), "" si impossible.

    La 16:9 part à YouTube (recherche, page de la vidéo, suggestions). La verticale devient la 1re image du Short
    (couverture TikTok, image de départ) et peut être posée à la main dans l'appli YouTube (page Clips)."""
    s = get_settings()
    try:
        peak = m.features.get("peak")
        at = peak if peak is not None and a <= peak <= b else (a + b) / 2
        frame = grab_frame(src, at)
        if frame is None:
            return "", ""
        tag = style.tag_for(m.title, m.features.get("text", ""), streamer_name(video))
        face = cam_crop(frame, cam)
        game = hide_cam(frame, cam)  # la facecam d'origine floutée : elle est reprise dans son propre cadre
        tall = style.thumbnail(game, face, text, tag, out.parent / f"{out.stem}_thumb.jpg", s.font_name)
        wide = style.thumbnail_wide(game, face, text, tag, out.parent / f"{out.stem}_thumb16.jpg", s.font_name)
        return (str(tall) if tall else ""), (str(wide) if wide else "")
    except Exception as e:
        log.warning("Miniature impossible : %s", e)
        return "", ""


FRAME0 = 0.02  # s : la miniature ne couvre que la toute 1re image du Short


def render_wide_master(src: Path, out: Path, body: list[tuple[float, float]], segments: list[dict]) -> str:
    """Version 16:9 plein écran du moment (comme dans le live, sous-titres en bas), gardée à côté du Short pour la
    vidéo de la semaine. "" si coupée (WIDE_MASTER=false) ou impossible : la compilation prendra alors le Short."""
    s = get_settings()
    if not s.wide_master:
        return ""
    try:
        ass = subtitles.build_wide_ass(segments, body, s.font_name) if s.wide_subtitles else ""
        return str(render.render_wide(src, body, ass, out.parent / f"{out.stem}_wide.mp4"))
    except Exception as e:
        log.warning("Version 16:9 du clip impossible (%s) : la vidéo de la semaine prendra le Short.", e)
        return ""


# appel à l'écran en fin de clip (essai « cta », jugé sur les abonnés gagnés pour 1000 vues)
CTA_TEXTS = {"abonne": "ABONNE-TOI POUR PLUS DE GTA 6", "partage": "ENVOIE ÇA À UN POTE QUI JOUE À GTA",
             "suite": "LA SUITE DEMAIN : ABONNE-TOI"}


def citation_title(video: Video, m, exp: dict) -> str:
    """Essai du style de titre : « citation » (« Streamer : « phrase culte » 😭 ») remplace le titre du clip quand
    une phrase marquante a été dite. Renvoie le style réellement utilisé (action sans citation possible)."""
    if experiments.value(exp, "title") != "citation":
        return "action"
    quote = m.features.get("quote") or engage.pick_quote("", m.features.get("text", ""))
    title = engage.tidy_title(engage.quote_title(quote, m.features.get("streamer") or streamer_name(video), m.hook))
    if not title or engage.too_close(title, video.title, engage.recent_titles()) or engage.bad_title(title):
        return "action"
    m.features["title_action"] = m.title
    m.title = title
    return "citation"


def comment(video: Video, m, segments: list[dict], a: float, b: float, teaser, body: list, out: Path) -> list:
    """Voix off de ce clip ([] si elle est impossible : l'essai ne doit jamais empêcher un montage)."""
    try:
        return commentary.build(segments, a, b, teaser, body, hook.strip_emojis(m.title),
                                m.features.get("streamer") or streamer_name(video), m.features.get("peak"), out)
    except Exception as e:
        log.warning("Voix de commentaire impossible, clip monté sans : %s", e)
        return []


def exp_of(exp: dict, react_zoom: bool, opened: str) -> dict:
    """Versions réellement utilisées pour ce Short (enregistrées pour l'apprentissage)."""
    out = {**exp, "zoom": "on" if react_zoom else "off"}
    out.pop("opening", None)
    if opened:
        out["opening"] = opened
    return out


def render_moments(video: Video, src: Path, segments: list[dict], moments: list) -> int:
    s = get_settings()
    video_id = video.id
    stop_if_skipped(video_id)
    set_status(video_id, "rendering")
    progress = Progress(video_id, every=0)
    created = 0
    tun = learning.current()
    todo = jobs(sorted(moments, key=lambda m: m.start), segments)
    dup_groups: set[str] = set()
    for k, (m, variant) in enumerate(todo):
        stop_if_stopping()
        progress(100 * k / len(todo))
        group = m.features.get("group") or uuid.uuid4().hex[:10]
        m.features["group"] = group
        if group in dup_groups:  # scène déjà montée ailleurs : ni la version TikTok ni la version YouTube
            continue
        with db.session() as ss:  # versions / parties déjà rendues avant un redémarrage
            done_paths = {c.path for c in ss.exec(select(Clip).where(Clip.video_id == video_id,
                                                                     Clip.group == group)).all()}
        if not done_paths and not variant and check_duplicate(video, m):
            dup_groups.add(group)
            continue
        t_render = time.monotonic()
        if variant:  # version YouTube courte : un seul morceau, déjà calé par short_window
            parts = [(m.start, m.end)]
        elif s.allow_parts:
            parts = highlights.split_parts(m.start, m.end, segments, s.part_max)
        else:  # un seul Short par moment : la partie 2 n'est presque jamais vue
            parts = [(m.start, min(m.end, m.start + learning.max_len()))]
        min_len = s.yt_clip_min if variant else s.clip_min
        cam = pick_layout(src, m.start, m.end)
        m.features["layout"] = "split" if cam else "classic"
        mag = render.magazine()
        m.features["style"] = "magazine" if mag else "tiktok"
        top = render.split_top(render.cam_height()) if cam and not mag else 0
        if not m.features.get("question"):  # analyse faite avant cette version
            m.features["question"] = engage.fallback_question(m.features.get("text", ""), m.title)
        exp = experiments.choose("clip")  # versions du montage (amélioration continue)
        exp["title"] = citation_title(video, m, exp)
        keywords = experiments.on(exp, "keywords")
        pop = experiments.on(exp, "pop")
        cta = CTA_TEXTS.get(experiments.value(exp, "cta"), "")
        ask = experiments.on(exp, "ask")
        tease, opening, open_q = None, "", ""
        if s.experiments and s.opening_test and experiments.value(exp, "opening"):
            tease, opening, open_q = plan_opening(experiments.value(exp, "opening"), segments, m, parts[0][0], m.end)
        elif use_teaser(tun):
            tease = highlights.teaser(segments, m.features.get("peak"), parts[0][0], m.end, s.teaser_seconds)
        for i, (a, b) in enumerate(parts, 1):
            label = f"Partie {i}/{len(parts)}" if len(parts) > 1 else ""
            out = s.clips_dir / str(video_id) / (f"{group}_yt.mp4" if variant else f"{group}_p{i}.mp4")
            if str(out) in done_paths:
                created += 1
                continue
            stop_if_stopping()
            t_i, body, punch, react_zoom = None, [(a, b)], None, False
            opened = opening if i == 1 else ""  # l'accroche ne concerne que la 1re partie
            thumb, thumb_wide, frame0 = "", "", False
            voice = []
            try:
                hook_text = (m.hook or m.title) if s.hook_title else ""
                if opened == "question":
                    hook_text = open_q
                png = ""
                if mag:  # titre d'ouverture dessiné à part (style.title_png), sans emoji à l'écran
                    hook_text = hook.strip_emojis(hook_text)
                elif hook_text and s.hook_emojis:
                    hook_text = hook.add_emojis(hook_text, m.title)
                    png = render_hook_png(hook_text, out)
                if not png:
                    hook_text = hook.strip_emojis(hook_text)
                t_i = tease if i == 1 else None
                body = (highlights.cut_silences(segments, a, b, s.silence_min, max_frac=s.silence_max_pct / 100,
                                                  min_len=min_len) if s.cut_silences else [(a, b)])
                end_text = (engage.end_card(m.features.get("question", ""), i, len(parts))
                            if ask and s.end_question else "")
                punch = punch_windows(m.features.get("peak"), body, t_i) if experiments.on(exp, "zoom") else None
                react_zoom = bool(punch)
                if opened == "zoom":
                    punch = opening_zoom(punch)
                dress = (dressing(video, src, out, m, cam, body, t_i, hook_text, experiments.on(exp, "rappel"))
                         if mag else Dressing())
                if mag and s.short_thumbnail and i == 1:
                    thumb, thumb_wide = make_thumbnail(video, src, out, m, cam, hook_text or m.title, a, b)
                    if thumb and s.thumb_first_frame:  # 1re image du Short = miniature (1/30 s, invisible à l'œil)
                        dress.extras.append((thumb, 0, 0.0, FRAME0, False))
                        frame0 = True
                if i == 1 and not label and commentary.wanted(group):
                    voice = comment(video, m, segments, a, b, t_i, body, out)
                    exp.pop("comment", None)  # voix prévue mais impossible sur ce clip : il ne compte dans aucun camp
                    if voice:
                        exp["comment"] = "on"
                ass_hook = "" if dress.title else hook_text
                hook_secs = s.title_seconds if mag else s.hook_seconds
                try:
                    pieces = ([t_i] if t_i else []) + body
                    ass = subtitles.build_ass(segments, a, b, s.font_name, label, ass_hook, hook_secs,
                                              hook_in_ass=not png, top=top,
                                              pieces=pieces if len(pieces) > 1 else None,
                                              end_text=end_text, end_seconds=s.end_seconds,
                                              keywords=keywords, pop=pop, cta=cta, sub_v=dress.sub_v,
                                              source=dress.source, source_from=dress.source_from, voice=voice)
                    render.render(src, a, b, ass, out, png, s.hook_seconds, cam, t_i, body if len(body) > 1 else None,
                                  punch, s.progress_bar, extras=dress.extras, **({"voice": voice} if voice else {}))
                except RuntimeError as e:
                    if not (t_i or len(body) > 1 or punch or s.progress_bar or len(dress.extras) > 1 or voice):
                        raise
                    if voice:
                        voice = []
                        exp.pop("comment", None)
                    log.warning("Montage dynamique impossible (%s), rendu simple.", str(e)[-200:])
                    t_i, body, punch, react_zoom = None, [(a, b)], None, False
                    if opened in ("pic", "zoom"):
                        opened = "titre"
                    # seuls le titre d'ouverture et la 1re image (miniature) restent
                    keep = [e for k, e in enumerate(dress.extras) if (k == 0 and dress.title) or e[0] == thumb]
                    ass = subtitles.build_ass(segments, a, b, s.font_name, label, ass_hook, hook_secs,
                                              hook_in_ass=not png, top=top, end_text=end_text,
                                              end_seconds=s.end_seconds, keywords=keywords, pop=pop, cta=cta,
                                              sub_v=dress.sub_v, source=dress.source, source_from=dress.source_from)
                    render.render(src, a, b, ass, out, png, s.hook_seconds, cam, extras=keep)
            except Exception as e:
                log.exception("Rendu échoué")
                status, err = "failed", str(e)
            else:
                status, err = "ready", ""
            finally:
                commentary.clean(out)
            wide = (render_wide_master(src, out, body, segments)
                    if status == "ready" and i == 1 and variant != "youtube" else "")
            title = m.title + (f" ({label.lower()})" if label else "")
            with db.session() as ss:
                clip = Clip(video_id=video_id, group=group, part=i, part_count=len(parts), start=a, end=b,
                            score=m.score, title=title, path=str(out), status=status,
                            description=err)
                ss.add(clip)
                ss.commit()
                learning.save_clip_info(clip.id, {**m.features, "title": m.title, "hook": m.hook,
                                                  "part": i, "part_count": len(parts),
                                                  "teaser": bool(t_i) if status == "ready" else False,
                                                  "cuts": len(body) - 1 if status == "ready" else 0,
                                                  "punch": bool(punch) if status == "ready" else False,
                                                  "thumb": thumb if status == "ready" else "",
                                                  "thumb_wide": thumb_wide if status == "ready" else "",
                                                  "thumb_frame0": frame0 and status == "ready",
                                                  **({"comment_text": " ".join(v.text for v in voice), "comment_by": voice[0].by,
                                                      "comment_rules": commentary.RULES}
                                                     if voice else {}),
                                                  "wide": wide, "cam": cam.as_dict() if cam is not None else None,
                                                  "wide_peak": highlights.out_time(body, m.features["peak"])
                                                  if wide and m.features.get("peak") is not None else None,
                                                  "exp": exp_of(exp, react_zoom, opened)
                                                  if status == "ready" else {},
                                                  **({"platform": m.features["platform"]}
                                                     if m.features.get("platform") else {})})
                if status == "ready":
                    created += 1
                    if s.auto_publish:
                        queue_posts(ss, clip)
            log.info("Rendu %s (%.0f s) : %.0f s de calcul", "YouTube court" if variant else "principal", b - a,
                     time.monotonic() - t_render)
            progress(100 * (k + i / len(parts)) / len(todo))
    stop_if_skipped(video_id)
    set_status(video_id, "done", error="")
    cleanup(video_id)
    return created


def platform_cuts() -> bool:
    """Deux versions par moment (YouTube court, TikTok > 1 min) : PLATFORM_CUTS, et les deux plateformes actives."""
    s = get_settings()
    return bool(s.platform_cuts and s.publish_youtube and s.publish_tiktok)


def jobs(moments: list, segments: list[dict]) -> list[tuple]:
    """[(moment, variante)] à monter : chaque moment tel quel (TikTok, ≥ CLIP_MIN), puis, si PLATFORM_CUTS, sa
    version courte pour YouTube (YT_CLIP_MIN à YT_CLIP_MAX s, voir highlights.short_window), même groupe."""
    s = get_settings()
    out = []
    for m in moments:
        if not platform_cuts():
            out.append((m, ""))
            continue
        a, b = highlights.short_window(segments, m.start, m.end, m.features.get("peak"), s.yt_clip_min,
                                       s.yt_clip_target, s.yt_clip_max)
        m.features["group"] = m.features.get("group") or uuid.uuid4().hex[:10]
        if b - a >= m.end - m.start - 1:  # déjà court : une seule version pour les deux plateformes
            out.append((m, ""))
            continue
        m.features["platform"] = "tiktok"
        short = copy.copy(m)
        text = highlights.text_between(segments, a, b)
        short.start, short.end = a, b
        short.features = {**m.features, "platform": "youtube", "text": text[:400],
                          "dedupe_text": text[:dedupe.TEXT_CHARS], "cut_long": [round(m.start, 1), round(m.end, 1)]}
        out += [(m, ""), (short, "youtube")]
    return out


def queue_posts(ss, clip: Clip) -> None:
    s = get_settings()
    only = ""
    info = ss.get(ClipInfo, clip.id)
    if info and info.data:
        try:
            only = json.loads(info.data).get("platform", "")
        except ValueError:
            only = ""
    for platform, enabled in (("youtube", s.publish_youtube), ("tiktok", s.publish_tiktok)):
        if only and platform != only:
            continue  # version faite pour l'autre plateforme (YouTube court / TikTok > 1 min)
        exists = ss.exec(select(Post).where(Post.clip_id == clip.id, Post.platform == platform)).first()
        if enabled and not exists:
            ss.add(Post(clip_id=clip.id, platform=platform))
    ss.commit()


def cleanup(video_id: int) -> None:
    work = video_dir(video_id)
    (work / "audio.wav").unlink(missing_ok=True)
    (work / "analysis.json").unlink(missing_ok=True)
    if not get_settings().keep_source_videos:
        for p in work.glob("source.*"):
            p.unlink(missing_ok=True)


def delete_video_files(video_id: int) -> None:
    shutil.rmtree(video_dir(video_id), ignore_errors=True)
