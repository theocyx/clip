"""Outils ffmpeg : durée, extraction audio, sonie par seconde."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

SR = 16000


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=120,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


# Les trous d'un enregistrement de live (morceaux perdus, coupure réseau) sont remplis de silence : sinon le son
# extrait est plus court que la vidéo, la transcription se décale de la durée des trous, et les sous-titres et les
# coupures des blancs tombent au mauvais endroit dans le clip (son haché, mots coupés).
SYNC = "aresample=async=1:first_pts=0"


def extract_audio(path: Path, wav: Path) -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vn", "-af", SYNC, "-ac", "1", "-ar", str(SR),
         "-c:a", "pcm_s16le", str(wav)],
        check=True,
    )
    return wav


def loudness_per_second(wav: Path) -> np.ndarray:
    """Niveau RMS (dB) pour chaque seconde de l'audio."""
    data = np.memmap(wav, dtype=np.int16, mode="r", offset=44)
    n = len(data) // SR
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        chunk = data[i * SR:(i + 1) * SR].astype(np.float32) / 32768.0
        out[i] = 20 * np.log10(np.sqrt(np.mean(chunk ** 2)) + 1e-6)
    return out
