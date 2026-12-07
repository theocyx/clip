"""Clip – tour gaming : fait les gros calculs du serveur Clip sur la carte graphique de ce PC.

Tourne en fond sous Windows (lancé à l'ouverture de session par install.ps1). Toutes les 3 s il demande au serveur
s'il y a du travail :
- transcription : Whisper large-v3 (whisper.cpp, carte graphique via Vulkan) ;
- question à l'IA : Ollama avec un modèle plus gros que celui du serveur (qwen3.5:9b par défaut) ;
- montage des Shorts en qualité maximale (60 images/s, x264 lent et fin, son 320 kb/s).

Si ce PC s'éteint ou se met en veille au milieu d'un calcul, le serveur s'en rend compte et termine lui-même.
Aucune dépendance : Python 3.10+ seul (bibliothèque standard).

    python clip_tower.py            # travaille en continu
    python clip_tower.py --check    # vérifie la configuration puis s'arrête
    python clip_tower.py --idle 30  # s'arrête après 30 min sans travail (tâche « une fois par jour »)
"""
from __future__ import annotations

import argparse
import array
import json
import logging
import logging.handlers
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

HOME = Path(os.environ.get("CLIP_TOWER_HOME") or Path(__file__).resolve().parent)
CONFIG = HOME / "config.json"
log = logging.getLogger("tour")

DEFAULTS = {
    "server": "",  # ex. https://debian13.tail5aaaeb.ts.net
    "token": "",  # GPU_TOKEN du .env du serveur
    "name": platform.node() or "tour",
    "whisper_cli": str(HOME / "whisper" / "whisper-cli.exe"),
    "whisper_model": str(HOME / "models" / "ggml-large-v3-q5_0.bin"),
    "vad_model": str(HOME / "models" / "ggml-silero-v5.1.2.bin"),
    "ffmpeg": "ffmpeg",
    "threads": 4,
    "ollama_url": "http://localhost:11434",
    "llm_model": "qwen3.5:9b",  # tient en entier dans 12 Go ; essai possible : bonsai-2:27b (8,3 Go)
    "poll_seconds": 3,
    "chunk_seconds": 600,
    # montage : "libx264" (meilleure image, processeur) ou "h264_amf" (carte graphique AMD, plus rapide)
    "render_encoder": "libx264",
    "render_preset": "slow",
    "render_crf": 16,
    "render_cache": 3,  # vidéos sources gardées (une source sert à plusieurs Shorts)
}
CHUNK_SEARCH = 15.0  # la coupure entre deux morceaux se fait sur le passage le plus calme des 15 dernières s


class Cancelled(Exception):
    """Le serveur a repris le calcul (ce PC a mis trop de temps à répondre)."""


def load_config(path: Path = CONFIG) -> dict:
    cfg = dict(DEFAULTS)
    if path.exists():
        cfg.update(json.loads(path.read_text(encoding="utf-8-sig")))
    cfg["server"] = cfg["server"].rstrip("/")
    return cfg


# ---------- Échanges avec le serveur ----------

class Server:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.base = cfg["server"] + "/api/gpu"

    def _req(self, method: str, path: str, body: dict | None = None, timeout: float = 60):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method, headers={
            "Authorization": f"Bearer {self.cfg['token']}", "Content-Type": "application/json",
            "User-Agent": "clip-tower"})
        return urllib.request.urlopen(req, timeout=timeout)

    def post(self, path: str, body: dict, timeout: float = 60) -> dict:
        body = {"name": self.cfg["name"], **body}
        with self._req("POST", path, body, timeout) as r:
            return json.loads(r.read() or b"{}")

    def download(self, job_id: int, dest: Path, what: str = "input") -> Path:
        path = f"/jobs/{job_id}/{what}" if what != "fonts" else "/fonts"
        part = dest.with_name(dest.name + ".part")
        with self._req("GET", path, timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        part.replace(dest)
        return dest

    def upload(self, job_id: int, path: Path) -> dict:
        with open(path, "rb") as f:
            req = urllib.request.Request(f"{self.base}/jobs/{job_id}/output", data=f, method="POST", headers={
                "Authorization": f"Bearer {self.cfg['token']}", "Content-Type": "video/mp4",
                "Content-Length": str(path.stat().st_size), "X-Tower-Name": self.cfg["name"],
                "User-Agent": "clip-tower"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read() or b"{}")


# ---------- Ce que ce PC sait faire ----------

def whisper_flags(cfg: dict) -> str:
    """Texte de l'aide de whisper-cli (pour n'utiliser que les options que cette version connaît)."""
    try:
        r = subprocess.run([cfg["whisper_cli"], "--help"], capture_output=True, text=True, timeout=30,
                           errors="replace", creationflags=_NO_WINDOW)
        return (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.SubprocessError):
        return ""


def ollama_models(cfg: dict) -> list[str]:
    try:
        with urllib.request.urlopen(cfg["ollama_url"].rstrip("/") + "/api/tags", timeout=5) as r:
            return [m.get("name", "") for m in json.loads(r.read()).get("models", [])]
    except (OSError, ValueError):
        return []


def ollama_exe() -> str:
    """ollama.exe installé par l'installateur (winget), sinon celui du PATH ("" si introuvable)."""
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    if os.environ.get("LOCALAPPDATA") and local.exists():
        return str(local)
    return shutil.which("ollama") or ""


def start_ollama(cfg: dict, wait: float = 30) -> bool:
    """Lance Ollama s'il ne répond pas (02/12 : tour rallumée sans Ollama, les moments étaient alors notés par
    la petite IA du serveur). True si Ollama répond ensuite."""
    if not cfg.get("llm_model") or ollama_models(cfg):
        return bool(cfg.get("llm_model"))
    exe = ollama_exe()
    if not exe:
        log.warning("Ollama introuvable : l'IA %s reste sur le serveur", cfg.get("llm_model"))
        return False
    log.info("Ollama ne répond pas : lancement de %s serve", exe)
    try:
        subprocess.Popen([exe, "serve"], env={**os.environ, "OLLAMA_VULKAN": "1"}, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    except OSError as e:
        log.warning("Ollama non lancé : %s", e)
        return False
    end = time.monotonic() + wait
    while time.monotonic() < end:
        if ollama_models(cfg):
            return True
        time.sleep(2)
    return False


OLLAMA_PROCS = ("ollama app.exe", "ollama.exe", "llama-server.exe")


def stop_ollama() -> bool:
    """Arrête Ollama et ses moteurs (llama-server…) : IA de la tour désactivée dans l'interface du serveur.
    True si quelque chose tournait."""
    if os.name != "nt":
        return False
    try:
        r = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, errors="replace",
                           timeout=30, creationflags=_NO_WINDOW)
        running = {line.split(",")[0].strip('"').lower() for line in (r.stdout or "").splitlines() if line}
        found = [p for p in OLLAMA_PROCS if p in running]
        if not found:
            return False
        args = ["taskkill", "/F", "/T"]
        for p in found:
            args += ["/IM", p]
        subprocess.run(args, capture_output=True, timeout=30, creationflags=_NO_WINDOW)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def capabilities(cfg: dict) -> dict:
    caps = {}
    if Path(cfg["whisper_cli"]).exists() and Path(cfg["whisper_model"]).exists() and shutil.which(cfg["ffmpeg"]):
        caps["transcribe"] = Path(cfg["whisper_model"]).stem.removeprefix("ggml-")
    caps["beat"] = 1  # signes de vie pendant les calculs
    enc = render_encoder(cfg)
    if enc:
        caps["render"] = enc
    want = cfg.get("llm_model") or ""
    if want and any(m in (want, want + ":latest") for m in ollama_models(cfg)):
        caps["llm"] = want
    return caps


def ffmpeg_has(cfg: dict, what: str, name: str) -> bool:
    try:
        r = subprocess.run([cfg["ffmpeg"], "-hide_banner", f"-{what}"], capture_output=True, text=True, timeout=30,
                           errors="replace", creationflags=_NO_WINDOW)
        return any(name in line.split()[:2] for line in (r.stdout or "").splitlines())
    except (OSError, subprocess.SubprocessError):
        return False


def render_encoder(cfg: dict) -> str:
    """Encodeur du montage, "" si ce ffmpeg ne peut pas monter (pas de sous-titres ass ou pas d'encodeur)."""
    if not shutil.which(cfg["ffmpeg"]) or not ffmpeg_has(cfg, "filters", "ass"):
        return ""
    want = cfg.get("render_encoder") or "libx264"
    if want != "libx264" and ffmpeg_has(cfg, "encoders", want):
        return want
    return "libx264" if ffmpeg_has(cfg, "encoders", "libx264") else ""


# ---------- Question à l'IA ----------

def run_llm(cfg: dict, payload: dict) -> dict:
    body = {"model": cfg["llm_model"], "prompt": payload["prompt"], "stream": False,
            "options": payload.get("options") or {}, "keep_alive": "30m", "think": False}
    if payload.get("json"):
        body["format"] = "json"
    try:
        return {"response": _generate(cfg, body, payload)}
    except urllib.error.HTTPError as e:
        if e.code != 400 or "think" not in e.read().decode(errors="replace"):
            raise
        body.pop("think")  # ancien modèle qui refuse l'option : on redemande sans
        return {"response": _generate(cfg, body, payload)}


def _generate(cfg: dict, body: dict, payload: dict) -> str:
    req = urllib.request.Request(cfg["ollama_url"].rstrip("/") + "/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=float(payload.get("timeout") or 600)) as r:
        return json.loads(r.read())["response"]


def unload_llm(cfg: dict) -> None:
    """Décharge le modèle d'IA de la carte graphique (12 Go ne suffisent pas pour lui et Whisper à la fois)."""
    if not cfg.get("llm_model"):
        return
    try:
        req = urllib.request.Request(cfg["ollama_url"].rstrip("/") + "/api/generate", data=json.dumps(
            {"model": cfg["llm_model"], "keep_alive": 0}).encode(), headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).close()
    except (OSError, ValueError):
        pass


# ---------- Transcription ----------

def wav_info(path: Path) -> tuple[int, int]:
    with wave.open(str(path), "rb") as w:
        return w.getframerate(), w.getnframes()


def read_frames(path: Path, start: float, end: float) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        w.setpos(min(w.getnframes(), int(start * sr)))
        return w.readframes(max(0, int((end - start) * sr))), sr


def cut_point(path: Path, start: float, end: float) -> float:
    """Fin du morceau placée sur le passage le plus calme juste avant `end` (évite de couper un mot)."""
    a = max(start + 1, end - CHUNK_SEARCH)
    raw, sr = read_frames(path, a, end)
    samples = array.array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    if sys.byteorder == "big":
        samples.byteswap()
    win = max(1, sr // 10)
    n = len(samples) // win
    if n < 2:
        return end
    energy = [sum(x * x for x in samples[i * win:(i + 1) * win]) for i in range(n)]
    best = min(range(n), key=energy.__getitem__)
    return a + (best + 0.5) * (end - a) / n


def write_chunk(src: Path, start: float, end: float, dest: Path) -> Path:
    raw, sr = read_frames(src, start, end)
    with wave.open(str(dest), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(raw)
    return dest


def _text(tokens: list[str]) -> str:
    """Recolle les morceaux de texte de whisper.cpp (un caractère accentué peut être coupé entre deux jetons)."""
    return "".join(tokens).encode("utf-8", "surrogateescape").decode("utf-8", "replace")


def parse_whisper_json(raw: bytes, offset: float) -> list[dict]:
    """Sortie « -ojf » de whisper-cli → [{start, end, text, words: [{start, end, word}]}] en secondes absolues."""
    data = json.loads(raw.decode("utf-8", "surrogateescape"))
    out = []
    for seg in data.get("transcription", []):
        words, cur = [], None
        for tok in seg.get("tokens", []):
            t = tok.get("text", "")
            if not t or t.startswith("[_") or (t.startswith("[") and t.endswith("]")):
                continue  # jetons spéciaux ([_BEG_], [_TT_123]…)
            a, b = tok.get("offsets", {}).get("from", 0) / 1000, tok.get("offsets", {}).get("to", 0) / 1000
            if cur is None or t[:1].isspace():
                cur = {"start": a, "end": b, "parts": [t]}
                words.append(cur)
            else:
                cur["parts"].append(t)
                cur["end"] = max(cur["end"], b)
        text = _text([seg.get("text", "")]).strip()
        if not text:
            continue
        o = seg.get("offsets", {})
        item = {"start": round(offset + o.get("from", 0) / 1000, 3), "end": round(offset + o.get("to", 0) / 1000, 3),
                "text": text, "words": []}
        for w in words:
            word = _text(w["parts"]).strip()
            if word:
                item["words"].append({"start": round(offset + w["start"], 3), "end": round(offset + w["end"], 3),
                                      "word": word})
        out.append(item)
    return out


def whisper_cmd(cfg: dict, wav: Path, out_base: Path, payload: dict, flags: str) -> list[str]:
    cmd = [cfg["whisper_cli"], "-m", cfg["whisper_model"], "-f", str(wav), "-of", str(out_base), "-ojf",
           "-t", str(cfg["threads"]), "-l", payload.get("language") or "auto"]
    if "--no-prints" in flags:
        cmd.append("-np")
    if payload.get("prompt") and "--prompt" in flags:
        cmd += ["--prompt", payload["prompt"]]
    if "--suppress-nst" in flags:
        cmd.append("-sns")  # pas de « [Musique] », « (rires) »… inventés
    if "--vad" in flags and Path(cfg.get("vad_model") or "").exists():
        cmd += ["--vad", "-vm", cfg["vad_model"]]  # saute les silences : moins d'hallucinations, plus rapide
    return cmd


def to_wav(cfg: dict, src: Path, dest: Path) -> Path:
    r = subprocess.run([cfg["ffmpeg"], "-y", "-v", "error", "-i", str(src), "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(dest)], capture_output=True, text=True, errors="replace",
                       creationflags=_NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg : {r.stderr[-400:]}")
    return dest


def run_transcribe(cfg: dict, srv: Server, job: dict, between=None) -> dict:
    """Transcrit l'audio du calcul morceau par morceau ; chaque morceau fini est envoyé au serveur aussitôt
    (s'il faut reprendre ailleurs, rien n'est perdu). `between()` est appelé entre deux morceaux."""
    payload, jid = job["payload"], job["id"]
    offset = float(payload.get("start") or 0)
    flags = whisper_flags(cfg)
    with tempfile.TemporaryDirectory(prefix="clip_tower_") as tmp:
        tmp = Path(tmp)
        unload_llm(cfg)
        audio = srv.download(jid, tmp / "audio.ogg")
        wav = to_wav(cfg, audio, tmp / "audio.wav")
        audio.unlink(missing_ok=True)
        sr, frames = wav_info(wav)
        length = frames / sr
        pos, chunk, t0 = 0.0, float(cfg["chunk_seconds"]), time.monotonic()
        log.info("Transcription %d : %d min d'audio", jid, length // 60)
        while pos < length - 0.5:
            end = length if length - pos <= chunk + CHUNK_SEARCH else cut_point(wav, pos, pos + chunk)
            part = write_chunk(wav, pos, end, tmp / "chunk.wav")
            out_base = tmp / "chunk"
            r = subprocess.run(whisper_cmd(cfg, part, out_base, payload, flags), capture_output=True, text=True,
                               errors="replace", creationflags=_NO_WINDOW)
            js = out_base.with_suffix(".json")
            if r.returncode != 0 or not js.exists():
                raise RuntimeError(f"whisper-cli : {(r.stderr or r.stdout)[-600:]}")
            segs = parse_whisper_json(js.read_bytes(), offset + pos)
            js.unlink()
            pos = end
            reply = srv.post(f"/jobs/{jid}/progress", {"pct": pos * 100 / length, "segments": segs,
                                                       "done": offset + pos})
            if reply.get("cancel"):
                raise Cancelled()
            speed = pos / max(1.0, time.monotonic() - t0)
            log.info("Transcription %d : %d / %d min (×%.0f temps réel)", jid, pos // 60, length // 60, speed)
            if between and reply.get("pending_llm"):
                between()
    return {"seconds": round(time.monotonic() - t0, 1)}


# ---------- Montage ----------

def video_args(cfg: dict, encoder: str) -> list[str]:
    """Encodage en qualité maximale : les plateformes réencodent derrière, plus l'image de départ est propre,
    plus le Short reste net après."""
    crf = int(cfg.get("render_crf") or 16)
    if encoder == "h264_amf":
        return ["-c:v", "h264_amf", "-usage", "transcoding", "-quality", "quality", "-rc", "cqp",
                "-qp_i", str(crf), "-qp_p", str(crf + 2), "-qp_b", str(crf + 4), "-profile:v", "high",
                "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", cfg.get("render_preset") or "slow", "-crf", str(crf),
            "-profile:v", "high", "-x264-params", "aq-mode=3", "-pix_fmt", "yuv420p"]


def cached_source(cfg: dict, srv: Server, job: dict) -> Path:
    """Vidéo source en cache (téléchargée une seule fois pour tous les Shorts d'une même vidéo)."""
    cache = HOME / "cache"
    cache.mkdir(exist_ok=True)
    key = "".join(c if c.isalnum() or c in "._-" else "_" for c in job["payload"]["src_key"])
    dest = cache / key
    size = int(job["payload"].get("src_size") or 0)
    if not dest.exists() or (size and dest.stat().st_size != size):
        old = sorted((p for p in cache.iterdir() if p.is_file() and p != dest), key=lambda p: p.stat().st_mtime)
        for p in old[:max(0, len(old) - int(cfg.get("render_cache") or 3) + 1)]:
            p.unlink(missing_ok=True)
        t0 = time.monotonic()
        srv.download(job["id"], dest, "source")
        log.info("Source %s téléchargée (%d Mo en %d s)", key, dest.stat().st_size >> 20, time.monotonic() - t0)
    os.utime(dest)
    return dest


def render_dir(cfg: dict, srv: Server, job: dict) -> Path:
    """Dossier de travail du montage, avec les polices du serveur dans fonts/ (mises à jour si besoin)."""
    work = HOME / "render"
    fonts = work / "fonts"
    fonts.mkdir(parents=True, exist_ok=True)
    key = str(job["payload"].get("fonts") or "")
    mark = fonts / ".key"
    if key and (not mark.exists() or mark.read_text() != key):
        import zipfile
        z = srv.download(job["id"], work / "fonts.zip", "fonts")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(fonts)
        z.unlink(missing_ok=True)
        mark.write_text(key)
    for p in work.iterdir():  # restes du montage précédent
        if p.is_file():
            p.unlink(missing_ok=True)
    return work


def run_render(cfg: dict, srv: Server, job: dict) -> dict:
    import zipfile
    payload, jid = job["payload"], job["id"]
    src = cached_source(cfg, srv, job)
    work = render_dir(cfg, srv, job)
    bundle = srv.download(jid, work / "bundle.zip")
    with zipfile.ZipFile(bundle) as zf:
        zf.extractall(work)
    bundle.unlink(missing_ok=True)
    out = work / "out.mp4"
    enc = render_encoder(cfg) or "libx264"
    t0 = time.monotonic()
    for e in dict.fromkeys([enc, "libx264"]):  # AMF qui échoue : on refait avec x264
        args = []
        for a in payload["args"]:
            if a == "{VIDEO}":
                args += video_args(cfg, e)
            else:
                args.append({"{SRC}": str(src), "{OUT}": str(out)}.get(a, a))
        r = subprocess.run([cfg["ffmpeg"]] + args, cwd=work, capture_output=True, text=True, errors="replace",
                           creationflags=_NO_WINDOW)
        if r.returncode == 0 and out.exists():
            enc = e
            break
        log.warning("Montage %d avec %s échoué : %s", jid, e, (r.stderr or "")[-400:])
    else:
        raise RuntimeError(f"ffmpeg : {(r.stderr or '')[-600:]}")
    secs = round(time.monotonic() - t0, 1)
    if not srv.upload(jid, out).get("ok"):
        raise Cancelled()
    log.info("Montage %d : %s en %.0f s (%d Mo)", jid, enc, secs, out.stat().st_size >> 20)
    out.unlink(missing_ok=True)
    return {"seconds": secs, "encoder": enc}


# ---------- Boucle principale ----------

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def keep_awake(on: bool) -> None:
    """Empêche la mise en veille de Windows pendant un calcul (la veille normale revient après)."""
    if os.name != "nt":
        return
    import ctypes
    flags = 0x80000000 | (0x00000001 if on else 0)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


class Tower:
    def __init__(self, cfg: dict):
        self.cfg, self.srv = cfg, Server(cfg)
        self.caps, self.caps_at = {}, 0.0
        # IA de la tour autorisée ? Réglé par l'utilisateur dans l'interface du serveur (oui/non), non par défaut :
        # sur non, Ollama (et llama-server) est arrêté et jamais relancé ; sur oui, la tour le lance s'il dort.
        self.llm_on, self.stop_at = None, float("-inf")  # None : pas encore de réponse du serveur
        self.stopped = False  # pour les tests

    def refresh_caps(self) -> dict:
        if self.llm_on is False and time.monotonic() - self.stop_at > 60:
            self.stop_at = time.monotonic()
            if stop_ollama():
                log.info("IA de la tour désactivée dans l'interface : Ollama arrêté")
                self.caps = {}
        if time.monotonic() - self.caps_at > 300 or not self.caps:
            self.caps = capabilities(self.cfg)
            if self.llm_on and self.cfg.get("llm_model") and "llm" not in self.caps and start_ollama(self.cfg):
                self.caps = capabilities(self.cfg)  # Ollama lancé : la tour reprend les notes de l'IA
            self.caps_at = time.monotonic()
        if not self.llm_on:
            self.caps.pop("llm", None)
        return self.caps

    def poll(self, kinds: list[str] | None = None) -> dict | None:
        caps = self.refresh_caps()
        kinds = [k for k in (kinds or ["llm", "render", "transcribe"]) if k in caps]
        reply = self.srv.post("/poll", {"caps": caps, "kinds": kinds})
        llm_on = bool(reply.get("llm"))
        if llm_on != self.llm_on:
            log.info("IA de la tour %s dans l'interface", "activée" if llm_on else "désactivée")
            self.llm_on, self.caps, self.stop_at = llm_on, {}, float("-inf")
        return reply.get("job")

    def heartbeat(self, jid: int, done: "threading.Event") -> None:
        """Signe de vie toutes les 15 s pendant un calcul (sinon le serveur croit la tour partie)."""
        while not done.wait(15):
            try:
                if self.srv.post(f"/jobs/{jid}/progress", {}).get("cancel"):
                    return
            except Exception:
                pass

    def run(self, job: dict) -> None:
        jid, kind = job["id"], job["kind"]
        keep_awake(True)
        done = threading.Event()
        threading.Thread(target=self.heartbeat, args=(jid, done), daemon=True).start()
        try:
            if kind == "llm":
                result = run_llm(self.cfg, job["payload"])
            elif kind == "transcribe":
                result = run_transcribe(self.cfg, self.srv, job, self.serve_llm)
            elif kind == "render":
                result = run_render(self.cfg, self.srv, job)
            else:
                raise RuntimeError(f"calcul inconnu : {kind}")
            self.srv.post(f"/jobs/{jid}/done", {"result": result})
            log.info("Calcul %d (%s) terminé", jid, kind)
        except Cancelled:
            log.info("Calcul %d (%s) repris par le serveur", jid, kind)
        except Exception as e:
            self._fail(jid, kind, e)
        finally:
            done.set()
            keep_awake(False)

    def _fail(self, jid: int, kind: str, e: Exception) -> None:
        log.exception("Calcul %d (%s) échoué", jid, kind)
        self.caps_at = float("-inf")  # revérifie ce qui marche encore (Ollama arrêté…)
        try:
            self.srv.post(f"/jobs/{jid}/done", {"error": f"{type(e).__name__}: {e}"[:900]})
        except Exception:
            pass

    def serve_llm(self) -> None:
        """Entre deux morceaux de transcription : répond aux questions à l'IA et fait les montages en attente
        (le serveur attend), puis libère la mémoire de la carte graphique pour Whisper."""
        try:
            for _ in range(50):
                job = self.poll(["llm", "render"])
                if not job:
                    return
                self.run(job)
        finally:
            unload_llm(self.cfg)

    def loop(self, idle_minutes: float = 0) -> None:
        last_work, wait = time.monotonic(), float(self.cfg["poll_seconds"])
        log.info("Tour prête : %s → %s", self.cfg["name"], self.cfg["server"])
        while not self.stopped:
            try:
                job = self.poll()
                wait = float(self.cfg["poll_seconds"])
            except Exception as e:
                log.warning("Serveur injoignable (%s), nouvel essai dans %d s", e, min(60, wait * 2))
                wait = min(60.0, wait * 2)
                job = None
            if job:
                self.run(job)
                last_work = time.monotonic()
                continue
            if idle_minutes and time.monotonic() - last_work > idle_minutes * 60:
                log.info("Plus de travail depuis %d min : arrêt", idle_minutes)
                return
            time.sleep(wait)


def single_instance(port: int = 47613):
    """Un seul exemplaire à la fois (tâche du matin + tâche d'ouverture de session) : un port local sert de verrou."""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        sock.close()
        return None
    return sock


def detect_gpu(log_txt: str) -> str:
    """Carte graphique annoncée par whisper.cpp (« ggml_vulkan: 0 = AMD Radeon RX 6700 XT | uma: 0 … »)."""
    for ln in log_txt.splitlines():
        if "ggml_vulkan" in ln and "=" in ln:
            return ln.split("=", 1)[1].split("|")[0].strip()
    return ""


def check(cfg: dict) -> int:
    ok = True
    print(f"Serveur : {cfg['server'] or '(vide)'}")
    caps = capabilities(cfg)
    print(f"Whisper : {caps.get('transcribe') or 'NON (whisper-cli, modèle ou ffmpeg introuvable)'}")
    print(f"IA      : {caps.get('llm') or 'NON (Ollama arrêté ou modèle ' + cfg['llm_model'] + ' absent)'}")
    print(f"Montage : {caps.get('render') or 'NON (ffmpeg sans libass ou sans encodeur)'}")
    if caps.get("transcribe"):
        flags = whisper_flags(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "test.wav"
            with wave.open(str(wav), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(b"\0\0" * 32000)
            t0 = time.monotonic()
            # sans -np : whisper.cpp écrit alors quelle carte graphique il utilise
            cmd = [c for c in whisper_cmd(cfg, wav, Path(tmp) / "out", {"language": "fr"}, flags) if c != "-np"]
            r = subprocess.run(cmd,
                               capture_output=True, text=True, errors="replace")
            log_txt = (r.stderr or "") + (r.stdout or "")
            gpu = detect_gpu(log_txt)
            print(f"Test Whisper : {'ok' if r.returncode == 0 else 'ÉCHEC'} en {time.monotonic() - t0:.1f} s"
                  f" — carte graphique : {gpu or 'non détectée (calcul sur le processeur)'}")
            ok &= r.returncode == 0
    try:
        Tower(cfg).srv.post("/poll", {"caps": caps, "kinds": []})
        print("Connexion au serveur : ok")
    except urllib.error.HTTPError as e:
        print(f"Connexion au serveur : ÉCHEC ({e.code} — jeton GPU_TOKEN faux ou absent du .env du serveur ?)")
        ok = False
    except Exception as e:
        print(f"Connexion au serveur : ÉCHEC ({e})")
        ok = False
    return 0 if ok and caps else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="vérifie la configuration puis s'arrête")
    ap.add_argument("--idle", type=float, default=0, help="s'arrête après N minutes sans travail")
    ap.add_argument("--config", default=str(CONFIG))
    args = ap.parse_args()
    cfg = load_config(Path(args.config))
    handlers = [logging.handlers.RotatingFileHandler(HOME / "clip_tower.log", maxBytes=2_000_000, backupCount=2,
                                                     encoding="utf-8")]
    if sys.stdout:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)
    if not cfg["server"] or not cfg["token"]:
        print(f"Configuration incomplète : renseigne server et token dans {args.config}")
        return 2
    if args.check:
        return check(cfg)
    lock = single_instance()
    if lock is None:
        log.info("La tour tourne déjà (autre fenêtre ou tâche) : rien à faire")
        return 0
    Tower(cfg).loop(args.idle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
