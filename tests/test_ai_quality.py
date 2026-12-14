"""IA de production (14/12) : notes calibrées par critères, moyenne des 2 lectures, repli du petit modèle,
questions à l'IA une par une avec priorité aux notes."""
import json
import threading
import time

from app import curate
from app.config import get_settings
from app.pipeline import llm


def test_blend_mixes_criteria(monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_rubric_mix", 0.5)
    crit = {"accroche": 9, "autonome": 8, "emotion": 9, "chute": 8}
    assert llm.blend(7.0, crit) == round(0.5 * 7 + 0.5 * (0.3 * 9 + 0.2 * 8 + 0.35 * 9 + 0.15 * 8), 1)
    assert llm.blend(3.0, crit) == 3.0  # plafond des règles (bavardage, hors GTA) gardé
    assert llm.blend(7.0, {"accroche": "x"}) == 7.0  # critères illisibles : note globale
    monkeypatch.setattr(get_settings(), "llm_rubric_mix", 0)
    assert llm.blend(7.0, crit) == 7.0


def test_parse_uses_criteria(monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_rubric_mix", 0.5)
    out = llm.parse(json.dumps({"pub": False, "score": 7.6, "criteres": {"accroche": 9, "autonome": 9,
                                                                         "emotion": 9, "chute": 9},
                                "title": "t", "hook": "h", "question": "q", "quote": "c"}))
    assert out[0] == 8.3
    assert llm.parse(json.dumps({"pub": True, "score": 9}))[0] == 0.0


def test_average_of_two_readings(monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "polish_average", True)
    monkeypatch.setattr(cfg, "polish", True)
    assert curate.note_reason({"llm": 7.4}, 8) == ""  # à moins d'1 point : attend sa relecture
    assert "trop basse" in curate.note_reason({"llm": 6.9}, 8)
    assert curate.note_reason({"llm": 7.4, "polished": True, "polish_score": 8.8}, 8) == ""  # moyenne 8,1
    assert "moyenne" in curate.note_reason({"llm": 8.5, "polished": True, "polish_score": 7.2}, 8)
    assert "trop basse" in curate.note_reason({"llm": 7.4, "polished": True}, 8)  # relecture impossible : 1re note
    assert curate.final_note({"llm": 7.4, "polish_score": 8.8}) == 8.1
    monkeypatch.setattr(cfg, "polish_average", False)
    assert "trop basse" in curate.note_reason({"llm": 7.4}, 8)
    assert "relecture" in curate.note_reason({"llm": 8.5, "polish_score": 7.8}, 8)


def test_small_model_takes_over(monkeypatch):
    monkeypatch.setattr(llm, "rate_model", lambda: "qwen3.5:9b")
    calls = []

    def ask(prompt, timeout=600, max_tokens=None, model="", priority=2, **k):
        calls.append((model, max_tokens, priority))
        if model:
            raise TimeoutError("trop long")
        return json.dumps({"score": 8.2, "title": "Il vole un avion GTA 6", "hook": "h", "question": "q",
                           "quote": "c"})

    monkeypatch.setattr(llm, "_ask_ollama", ask)
    out = llm.rate("il vole un avion en plein braquage", "GTA 6 RP", "ollama")
    assert out and out[0] == 8.2
    assert calls == [("qwen3.5:9b", llm.RATE_TOKENS, 0), ("", llm.RATE_TOKENS, 0)]


def test_unreadable_answer_retried(monkeypatch):
    monkeypatch.setattr(llm, "rate_model", lambda: "big")
    monkeypatch.setattr(llm, "provider", lambda: "ollama")
    answers = iter(["   ", json.dumps({"score": 7.9, "title": "GTA 6", "question": "Tu fuis ?"})])
    monkeypatch.setattr(llm, "_ask_ollama", lambda *a, **k: next(answers))
    assert llm.polish("texte du moment", "titre")[0] == 7.9


def test_gate_serves_notes_first():
    gate = llm._Gate()
    order = []
    release = threading.Event()

    def first():
        with gate.hold(2):
            release.wait(2)

    def job(name, prio):
        with gate.hold(prio):
            order.append(name)

    t0 = threading.Thread(target=first)
    t0.start()
    time.sleep(0.05)
    a = threading.Thread(target=job, args=("actu", 2))
    a.start()
    time.sleep(0.05)
    b = threading.Thread(target=job, args=("note", 0))
    b.start()
    time.sleep(0.05)
    release.set()
    for t in (t0, a, b):
        t.join(2)
    assert order == ["note", "actu"]


def _segs():
    # 30 phrases de 4 s : [0-4] « phrase 0 »…
    return [{"start": 4.0 * i, "end": 4.0 * i + 3.8, "text": f"phrase {i} ."} for i in range(30)]


def test_window_and_recut():
    from app.pipeline import highlights
    segs = _segs()
    idx, a, b = highlights.window(segs, 40, 80, 15)
    assert segs[idx[a]]["start"] == 40 and segs[idx[b]]["start"] == 76
    assert segs[idx[0]]["end"] > 25 and segs[idx[-1]]["start"] < 95
    # trop court (2 phrases) : prolongé jusqu'au minimum
    st, en = highlights.recut(segs, 10, 11, 30, 50, 200)
    assert 30 <= en - st <= 50 and st == 39.7
    # trop long : raccourci à la fin
    st, en = highlights.recut(segs, 0, 29, 30, 50, 200)
    assert en - st <= 50 and st == 0
    assert highlights.recut(segs, 5, 3, 30, 50, 200) is None


def test_rate_returns_cut(monkeypatch):
    monkeypatch.setattr(llm, "rate_model", lambda: "")
    seen = {}

    def ask(prompt, **k):
        seen["prompt"] = prompt
        return json.dumps({"pub": False, "debut": 2, "fin": 9, "score": 8, "title": "t", "hook": "h",
                           "question": "q", "quote": "c"})

    monkeypatch.setattr(llm, "_ask_ollama", ask)
    out = llm.rate("[1] (0 s) a\n[2] (4 s) b", "GTA 6", "ollama", cut={"a": 2, "b": 8, "lo": 61, "hi": 75})
    assert out[5] == (2, 9)
    assert "phrase 2 à la phrase 8" in seen["prompt"] and '"debut"' in seen["prompt"]
    out = llm.rate("texte", "GTA 6", "ollama")
    assert len(out) == 5 and '"debut"' not in seen["prompt"]


def test_recut_moment_respects_neighbours():
    from app.pipeline import highlights, process
    segs = _segs()
    m = highlights.Moment(40, 80, 0.5)
    other = highlights.Moment(90, 120, 0.4)
    idx, a, b = highlights.window(segs, 40, 80, 15)
    # l'IA démarre 2 phrases plus tôt et finit au même endroit
    text = process.recut_moment(m, [m, other], segs, idx, (a - 1, b + 1), 30, 50, 200)
    assert text and m.start == 31.7 and m.features["cut_before"] == [40, 80]
    # empiéter sur le moment suivant : refusé
    m2 = highlights.Moment(40, 80, 0.5)
    assert process.recut_moment(m2, [m2, other], segs, idx, (b + 1, len(idx)), 30, 50, 200) == ""
