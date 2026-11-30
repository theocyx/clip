"""Tour gaming (worker GPU sous Windows, voir tower/) : file des calculs lourds qu'elle vient chercher.

La tour interroge le serveur (/api/gpu/…) toutes les quelques secondes. Tant qu'elle répond, la transcription
(Whisper large-v3 sur sa carte graphique) et les questions à l'IA (modèle 14B) lui sont confiées. Si elle se tait
(éteinte, en veille, plantée), le serveur reprend le calcul lui-même là où elle s'était arrêtée : les clips GTA 6
ne restent jamais bloqués à cause d'elle.

Deux processus se partagent cette file : le site (qui répond à la tour) et le worker (qui crée les calculs et
attend leur résultat). Ils se parlent par la base et par le dossier /data commun."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import update
from sqlmodel import col, select

from . import db
from .config import get_settings
from .models import GpuJob, Video, now

log = logging.getLogger(__name__)
KINDS = ("llm", "transcribe")  # ordre de priorité : une question à l'IA passe avant une transcription
FINAL = ("done", "failed", "lost")


# ---------- Présence de la tour ----------

def _presence_file() -> Path:
    return get_settings().data_dir / "gpu_worker.json"


def enabled() -> bool:
    return bool(get_settings().gpu_token)


def hello(name: str, caps: dict | None = None) -> None:
    """La tour vient de donner signe de vie (appelé par le site à chaque requête de la tour)."""
    f = _presence_file()
    old = status()
    data = {"name": name[:60], "seen": time.time(), "caps": caps if caps is not None else old.get("caps", {}),
            "since": old.get("since") if old.get("online") else time.time(), "done": old.get("done", 0)}
    tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(f)


def status() -> dict:
    """{"online", "name", "seen", "caps", "done"} — online : la tour a donné signe de vie récemment."""
    try:
        data = json.loads(_presence_file().read_text())
    except (OSError, ValueError):
        return {"online": False, "caps": {}}
    data["online"] = enabled() and time.time() - float(data.get("seen", 0)) < get_settings().gpu_offline_after
    return data


def online() -> bool:
    return status()["online"]


def can(kind: str) -> bool:
    """Tour allumée et capable de ce calcul (elle annonce ce qu'elle sait faire)."""
    st = status()
    return st["online"] and bool(st.get("caps", {}).get(kind))


def _count_done() -> None:
    f = _presence_file()
    try:
        data = json.loads(f.read_text())
        data["done"] = int(data.get("done", 0)) + 1
        tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(f)
    except (OSError, ValueError):
        pass


# ---------- Côté site : ce que la tour demande ----------

def job_view(job: GpuJob) -> dict:
    return {"id": job.id, "kind": job.kind, "payload": json.loads(job.payload or "{}"), "has_input": bool(job.input)}


def pending(kind: str = "llm") -> int:
    with db.session() as s:
        return len(s.exec(select(GpuJob.id).where(GpuJob.kind == kind, GpuJob.status == "queued")).all())


def claim(name: str, kinds: list[str] | None = None) -> GpuJob | None:
    """Donne à la tour le prochain calcul en attente (les questions à l'IA d'abord)."""
    kinds = [k for k in KINDS if k in (kinds or KINDS)]
    with db.session() as s:
        for kind in kinds:
            for job in s.exec(select(GpuJob).where(GpuJob.kind == kind, GpuJob.status == "queued")
                              .order_by(col(GpuJob.id))).all():
                t = now()
                # mise à jour conditionnelle : si le serveur l'a abandonné entre-temps, on passe au suivant
                r = s.exec(update(GpuJob).where(GpuJob.id == job.id, GpuJob.status == "queued")
                           .values(status="running", worker=name[:60], claimed_at=t, heartbeat_at=t))
                s.commit()
                if r.rowcount:
                    s.refresh(job)
                    return job
    return None


def get(job_id: int) -> GpuJob | None:
    with db.session() as s:
        return s.get(GpuJob, job_id)


def _mine(s, job_id: int, name: str) -> GpuJob | None:
    job = s.get(GpuJob, job_id)
    if job is None or job.status != "running" or job.worker != name[:60]:
        return None
    return job


def report(job_id: int, name: str, pct: float | None = None, segments: list | None = None,
           done: float | None = None) -> bool:
    """Avancement envoyé par la tour (et phrases déjà transcrites). Faux si le calcul ne lui appartient plus
    (le serveur l'a repris) : elle doit alors l'abandonner."""
    with db.session() as s:
        job = _mine(s, job_id, name)
        if job is None:
            return False
        if job.partial and (segments or done is not None):
            lines = []
            for seg in segments or []:
                item = _clean_segment(seg)
                if item:
                    lines.append(json.dumps({"seg": item}, ensure_ascii=False))
            if done is not None:
                lines.append(json.dumps({"done": float(done)}))
            with open(job.partial, "a") as f:
                f.write("".join(x + "\n" for x in lines))
                f.flush()
                os.fsync(f.fileno())
        if pct is not None:
            job.progress = round(max(0.0, min(100.0, float(pct))), 1)
        job.heartbeat_at = now()
        s.add(job)
        s.commit()
        return True


def _clean_segment(seg) -> dict | None:
    """Phrase au format de app/pipeline/transcribe ({start, end, text, words}), None si illisible."""
    try:
        words = [{"start": float(w["start"]), "end": float(w["end"]), "word": str(w["word"]).strip()}
                 for w in seg.get("words") or [] if str(w.get("word", "")).strip()]
        text = str(seg.get("text", "")).strip()
        if not text:
            return None
        start, end = float(seg["start"]), float(seg["end"])
        return {"start": start, "end": end, "text": text, "words": fit_words(words, start, end)}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def fit_words(words: list[dict], start: float, end: float) -> list[dict]:
    """Recale les mots dans leur phrase. Avec le filtre anti-silence (VAD) de whisper.cpp, les phrases sont à la bonne
    heure mais les mots gardent l'horloge sans les silences : ils prennent du retard (2 min au bout de 20 min vu le
    30/11), d'où sous-titres et coupes faux. Les mots qui débordent de leur phrase y sont ramenés en gardant leur
    rythme."""
    if not words or end <= start:
        return words
    w0, w1 = min(w["start"] for w in words), max(w["end"] for w in words)
    if w0 >= start - 0.3 and w1 <= end + 0.3:
        return words
    k = (end - start) / (w1 - w0) if w1 - w0 > 0.05 else 0.0
    if k > 1.0 or not k:
        k = min(1.0, k) if k else 0.0
    out = []
    for w in words:
        a = start + (w["start"] - w0) * k
        b = start + (w["end"] - w0) * k
        out.append({"start": round(min(a, end), 3), "end": round(min(max(b, a), end), 3), "word": w["word"]})
    return out


def finish(job_id: int, name: str, result: dict | None = None, error: str = "") -> bool:
    with db.session() as s:
        job = _mine(s, job_id, name)
        if job is None:
            return False
        job.status = "failed" if error else "done"
        job.error = error[:1000]
        job.result = json.dumps(result or {}, ensure_ascii=False)
        job.progress = 100.0 if not error else job.progress
        job.finished_at = job.heartbeat_at = now()
        s.add(job)
        s.commit()
    if not error:
        _count_done()
    return True


# ---------- Côté worker : confier un calcul et attendre ----------

def _create(kind: str, payload: dict, input: str = "", partial: str = "") -> int:
    with db.session() as s:
        job = GpuJob(kind=kind, payload=json.dumps(payload, ensure_ascii=False), input=input, partial=partial)
        s.add(job)
        s.commit()
        return job.id


def _drop(job_id: int, why: str) -> None:
    """Le serveur reprend la main : la tour verra que le calcul n'est plus à elle et l'abandonnera."""
    with db.session() as s:
        s.exec(update(GpuJob).where(GpuJob.id == job_id, col(GpuJob.status).in_(("queued", "running")))
               .values(status="lost", error=why[:300], finished_at=now()))
        s.commit()


def _silent(job: GpuJob) -> bool:
    """Calcul pris par la tour mais plus de nouvelles depuis trop longtemps."""
    last = job.heartbeat_at or job.claimed_at or job.created_at
    return now() - last > timedelta(seconds=max(30, 2 * get_settings().gpu_offline_after))


def ask(prompt: str, options: dict, json_mode: bool, timeout: float) -> str | None:
    """Question à l'IA de la tour (modèle plus gros). None si elle ne répond pas : l'IA du serveur prend le relais."""
    s = get_settings()
    job_id = _create("llm", {"prompt": prompt, "options": options, "json": json_mode, "timeout": timeout})
    t0 = time.monotonic()
    while True:
        time.sleep(0.5)
        job = get(job_id)
        if job is None:
            return None
        if job.status == "done":
            try:
                return str(json.loads(job.result).get("response", ""))
            except ValueError:
                return None
        if job.status in FINAL:
            log.info("Tour gaming : question à l'IA échouée (%s), IA du serveur à la place", job.error[:200])
            return None
        waited = time.monotonic() - t0
        why = ""
        if job.status == "queued" and (waited > s.gpu_llm_pickup or not online()):
            why = "pas prise à temps par la tour"
        elif job.status == "running" and status().get("caps", {}).get("beat") and _silent(job):
            # seule une tour qui envoie des signes de vie pendant le calcul (caps « beat ») peut être jugée muette ;
            # les anciennes restent bloquées pendant l'appel à Ollama : pour elles, seul le délai global compte
            why = "la tour ne répond plus"
        elif waited > timeout + 30:
            why = "trop longue"
        if why:
            _drop(job_id, why)
            log.info("Tour gaming : question à l'IA %s, IA du serveur à la place", why)
            return None


def make_upload(wav: Path, start: float) -> Path:
    """Audio compressé (Opus) à partir de `start` : 4 h de live ≈ 90 Mo au lieu de 460 Mo en WAV."""
    out = wav.with_name("gpu_audio.ogg")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(wav), "-ac", "1",
                        "-c:a", "libopus", "-b:a", "48k", str(out)], capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(f"ffmpeg : {r.stderr[-300:]}")
    return out


def transcribe(wav: Path, partial: Path, start: float, length: float, total: float, on_progress=None,
               should_stop=None) -> str:
    """Fait transcrire l'audio par la tour à partir de `start`. Les phrases arrivent au fur et à mesure dans
    `partial` (même format que la transcription locale). Renvoie :
    "done" (tout est transcrit), "fallback" (la tour a lâché : le serveur continue depuis là où elle en est)
    ou "stopped" (arrêt du worker demandé)."""
    s = get_settings()
    try:
        upload = make_upload(wav, start)
    except Exception as e:
        log.warning("Tour gaming : audio non préparé (%s), transcription sur le serveur", e)
        return "fallback"
    job_id = _create("transcribe", {"start": start, "length": length, "language": s.whisper_language,
                                    "prompt": s.whisper_prompt}, input=str(upload), partial=str(partial))
    log.info("Transcription confiée à la tour gaming (à partir de %d s)", start)
    t0 = time.monotonic()
    try:
        while True:
            time.sleep(2)
            job = get(job_id)
            if job is None:
                return "fallback"
            if on_progress and job.progress:
                done_s = start + (length - start) * job.progress / 100
                on_progress(min(99.0, done_s * 100 / max(total, 1)))
            if job.status == "done":
                log.info("Tour gaming : transcription finie en %d min", (time.monotonic() - t0) // 60)
                return "done"
            if job.status in FINAL:
                log.warning("Tour gaming : transcription abandonnée (%s), le serveur continue", job.error[:200])
                return "fallback"
            if should_stop and should_stop():
                _drop(job_id, "arrêt du serveur")
                return "stopped"
            why = ""
            if job.status == "queued" and not online():
                why = "tour éteinte"
            elif job.status == "running" and _silent(job):
                why = "la tour ne répond plus"
            if why:
                _drop(job_id, why)
                log.warning("Tour gaming : %s, le serveur reprend la transcription", why)
                return "fallback"
    finally:
        upload.unlink(missing_ok=True)


def drop_orphans() -> int:
    """Au démarrage du worker : les calculs d'avant le redémarrage n'ont plus personne qui les attend."""
    with db.session() as s:
        r = s.exec(update(GpuJob).where(col(GpuJob.status).in_(("queued", "running")))
                   .values(status="lost", error="redémarrage du serveur", finished_at=now()))
        s.commit()
        return r.rowcount


# ---------- File d'attente « une fois par jour » ----------

def hold(video: Video) -> bool:
    """Vrai si cette vidéo attend la tour (GPU_WAIT_HOURS) : VOD seulement, jamais un live (GTA 6 frais)."""
    s = get_settings()
    if s.gpu_wait_hours <= 0 or not enabled() or video.is_live or online():
        return False
    if not video.created_at or now() - video.created_at > timedelta(hours=s.gpu_wait_hours):
        return False
    return not (s.videos_dir / str(video.id) / "transcript.json").exists()


def cleanup(days: float = 2) -> int:
    """Efface les calculs terminés de plus de `days` jours."""
    with db.session() as s:
        old = s.exec(select(GpuJob).where(col(GpuJob.status).in_(FINAL),
                                          GpuJob.created_at < now() - timedelta(days=days))).all()
        for j in old:
            s.delete(j)
        s.commit()
    return len(old)


def summary() -> dict:
    """Pour l'affichage : état de la tour et calculs des dernières 24 h."""
    st = status()
    with db.session() as s:
        recent = s.exec(select(GpuJob).where(GpuJob.created_at > now() - timedelta(hours=24))).all()
    caps = st.get("caps", {}) or {}
    seen = st.get("seen")
    return {"enabled": enabled(), "online": st["online"], "name": st.get("name", ""),
            "seen": datetime.fromtimestamp(seen, timezone.utc).replace(tzinfo=None) if seen else None,
            "whisper": caps.get("transcribe") or "", "llm": caps.get("llm") or "",
            "done_24h": sum(j.status == "done" for j in recent),
            "transcribed_24h": sum(j.status == "done" and j.kind == "transcribe" for j in recent),
            "lost_24h": sum(j.status in ("lost", "failed") for j in recent),
            "running": next((j for j in recent if j.status == "running" and j.kind == "transcribe"), None)}
