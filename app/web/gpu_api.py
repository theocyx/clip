"""API de la tour gaming (tower/clip_tower.py) : elle vient chercher les calculs lourds et renvoie les résultats.

Protégée par le jeton GPU_TOKEN (en-tête « Authorization: Bearer … ») et non par la connexion du site."""
from __future__ import annotations

import hmac
from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from .. import gpu
from ..config import get_settings


def tower_auth(authorization: str = Header("")):
    token = get_settings().gpu_token
    if not token:
        raise HTTPException(404, "Tour gaming désactivée (GPU_TOKEN vide)")
    given = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(given.encode(), token.encode()):
        raise HTTPException(401, "Jeton invalide")


router = APIRouter(prefix="/api/gpu", dependencies=[Depends(tower_auth)])


class Poll(BaseModel):
    name: str = "tour"
    caps: dict = {}
    kinds: list[str] | None = None


class Progress(BaseModel):
    name: str = "tour"
    pct: float | None = None
    segments: list[dict] = []
    done: float | None = None


class Done(BaseModel):
    name: str = "tour"
    result: dict = {}
    error: str = ""


@router.post("/poll")
def poll(body: Poll):
    gpu.hello(body.name, body.caps)
    job = gpu.claim(body.name, body.kinds)
    # llm : l'utilisateur autorise ou non l'IA de la tour (sur non, elle arrête Ollama)
    return {"job": gpu.job_view(job) if job else None, "llm": gpu.llm_enabled()}


@router.get("/jobs/{job_id}/input")
def job_input(job_id: int):
    job = gpu.get(job_id)
    if job is None or job.status != "running" or not job.input or not Path(job.input).exists():
        raise HTTPException(404, "Pas de fichier pour ce calcul")
    return FileResponse(job.input, filename=Path(job.input).name)


@router.post("/jobs/{job_id}/progress")
def job_progress(job_id: int, body: Progress):
    gpu.hello(body.name)
    ok = gpu.report(job_id, body.name, body.pct, body.segments, body.done)
    # pending_llm : calculs courts (IA, montage) que la tour fait entre deux morceaux de transcription
    return {"cancel": not ok, "pending_llm": gpu.pending("llm") + gpu.pending("render")}


@router.get("/jobs/{job_id}/source")
def job_source(job_id: int):
    """Vidéo source d'un montage (la tour la garde en cache : une seule fois par vidéo)."""
    p = gpu.source_path(job_id)
    if p is None:
        raise HTTPException(404, "Pas de source pour ce calcul")
    return FileResponse(p, filename=p.name)


@router.post("/jobs/{job_id}/output")
async def job_output(job_id: int, request: Request, x_tower_name: str = Header("tour")):
    """Short monté par la tour : reçu dans un fichier temporaire puis mis à sa place."""
    import asyncio

    tmp = gpu.output_tmp(job_id, x_tower_name)
    if tmp is None:
        raise HTTPException(409, "Ce montage n'est plus à la tour")
    try:
        with open(tmp, "wb") as f:
            async for c in request.stream():
                if c:
                    await asyncio.to_thread(f.write, c)
        ok = gpu.save_output(job_id, x_tower_name, tmp)
    finally:
        tmp.unlink(missing_ok=True)
    gpu.hello(x_tower_name)
    return {"ok": ok}


@router.get("/fonts")
def fonts():
    return FileResponse(gpu.fonts_zip(), filename="fonts.zip")


@router.post("/jobs/{job_id}/done")
def job_done(job_id: int, body: Done):
    gpu.hello(body.name)
    return {"ok": gpu.finish(job_id, body.name, body.result, body.error)}


# ---------- Fichiers d'installation de la tour (publics : du code, aucun secret) ----------

TOWER_DIR = Path(__file__).resolve().parents[2] / "tower"
files = APIRouter(prefix="/tower")


def public_base(request: Request) -> str:
    """Adresse du serveur vue de l'extérieur (derrière Tailscale Funnel : https + nom public)."""
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{proto}://{host}"


@files.get("/install.ps1")
def install_script(request: Request):
    text = (TOWER_DIR / "install.ps1").read_text(encoding="utf-8-sig")
    text = text.replace('"__CLIP_SERVER__"', f'"{public_base(request)}"', 1)
    return PlainTextResponse(text, media_type="text/plain; charset=utf-8")


@files.get("/clip_tower.py")
def tower_script():
    return PlainTextResponse((TOWER_DIR / "clip_tower.py").read_text(encoding="utf-8"),
                             media_type="text/plain; charset=utf-8")
