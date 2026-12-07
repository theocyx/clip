"""Analyse des moments forts : signaux objectifs (chat, cris) dans la note, IA du serveur plus forte, tour sans IA."""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from app import gpu, health
from app.config import get_settings
from app.pipeline import highlights, llm

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("clip_tower_sig", ROOT / "tower" / "clip_tower.py")
tower = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tower)


def test_signal_bonus_only_for_exceptional_peaks():
    assert highlights.signal_bonus({"chat_peak": 2.5, "spike_peak": 2.9}, 1.0, 0.5) == 0  # agitation normale
    assert highlights.signal_bonus({"chat_peak": 4.0}, 1.0, 0.5) == 1.0  # le chat explose
    assert highlights.signal_bonus({"chat_peak": 3.5, "spike_peak": 4.0}, 1.0, 0.5) == 1.0
    assert highlights.signal_bonus({"chat_peak": 4.0, "spike_peak": 4.0}, 0, 0) == 0  # coupé
    assert "chat" in highlights.signal_hint({"chat_peak": 3.2})
    assert highlights.signal_hint({"chat_peak": 1.0, "spike_peak": 0.5}) == ""


def test_moments_carry_their_chat_peak():
    n = 600
    loud = np.random.default_rng(1).normal(0, 1, n)
    chat = np.zeros(n)
    chat[300:306] = 60  # rafale de 6 s
    segs = [{"start": float(i), "end": float(i + 4), "text": "bla", "words": []} for i in range(0, n - 4, 5)]
    ms = highlights.find_moments(loud, segs, count=1, target=40, min_len=30, max_len=58, chat=chat, chat_weight=0.5)
    best = ms[0]
    assert best.start <= 303 <= best.end and best.features["chat_peak"] >= 3.0
    assert best.features["chat_peak"] > best.features["chat"]  # la rafale ne se perd pas dans la moyenne


def test_hint_reaches_the_ai(monkeypatch):
    seen = {}
    monkeypatch.setattr(llm, "_ask_ollama", lambda p, **k: seen.update(p=p, k=k) or '{"score": 7.1, "title": "t"}')
    llm.rate("il saute du pont", "GTA 6", "ollama", hint="le chat du live explose de réactions pendant ce passage")
    assert "Indice : le chat du live explose" in seen["p"]


def test_server_rates_with_bigger_model_when_downloaded(monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "ollama_url", "http://ollama:11434")
    monkeypatch.setattr(cfg, "ollama_rate_model", "qwen2.5:7b")
    llm._rate_checked.clear()

    class R:
        def __init__(self, names):
            self.names = names

        def json(self):
            return {"models": [{"name": n} for n in self.names]}

    monkeypatch.setattr(llm.httpx, "get", lambda *a, **k: R(["qwen2.5:3b", "qwen2.5:7b"]))
    assert llm.rate_model() == "qwen2.5:7b"
    llm._rate_checked.clear()
    monkeypatch.setattr(llm.httpx, "get", lambda *a, **k: R(["qwen2.5:3b"]))
    assert llm.rate_model() == ""  # pas téléchargé : le 3b note, sans bloquer pour télécharger
    llm._rate_checked.clear()


def test_tower_starts_ollama_when_it_is_not_running(monkeypatch):
    cfg = dict(tower.DEFAULTS)
    state = {"up": False, "started": []}
    monkeypatch.setattr(tower, "ollama_models", lambda c: ["qwen2.5:14b"] if state["up"] else [])
    monkeypatch.setattr(tower, "ollama_exe", lambda: "ollama.exe")

    def fake_popen(args, **k):
        state["started"].append(args)
        state["up"] = True

    monkeypatch.setattr(tower.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(tower.time, "sleep", lambda s: None)
    assert tower.start_ollama(cfg, wait=5)
    assert state["started"] == [["ollama.exe", "serve"]]
    assert tower.start_ollama(cfg)  # déjà lancé : rien de plus
    assert len(state["started"]) == 1


def test_ask_ollama_sans_reflexion(monkeypatch):
    """think=false envoyé au serveur ; un modèle qui refuse l'option est redemandé sans."""
    from app.config import get_settings
    from app.pipeline import llm
    monkeypatch.setattr(get_settings(), "gpu_llm", False, raising=False)
    monkeypatch.setattr(get_settings(), "ollama_url", "http://x")
    sent = []

    class R:
        def __init__(self, code):
            self.status_code, self.text = code, "does not support thinking" if code == 400 else ""

        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "ok"}

    def post(url, json=None, timeout=0):
        sent.append(dict(json))
        return R(400 if len(sent) == 1 else 200)

    monkeypatch.setattr(llm.httpx, "post", post)
    assert llm._ask_ollama("p") == "ok"
    assert sent[0]["think"] is False and "think" not in sent[1]
