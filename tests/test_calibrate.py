"""Calibrage des IA qui notent : nos meilleurs Shorts publiés valent 8, une IA qui ne les distingue pas des pires
ne note plus les clips, la relecture lit tout le texte du clip."""
import json
import time
from datetime import timedelta

import httpx
import pytest
from sqlmodel import select

from app import curate, db
from app.config import get_settings
from app.models import Clip, ClipInfo, Post, PostStat, Setting, Video, now
from app.pipeline import calibrate, cloud, llm

MODELS = {"https://api.groq.com/openai/v1": ["openai/gpt-oss-120b"],
          "https://api.mistral.ai/v1": ["mistral-medium-latest"]}


def resp(code, data):
    return httpx.Response(code, json=data, request=httpx.Request("POST", "https://x"))


def answer(score):
    out = {"score": score, "title": "Titre", "hook": "Accroche", "question": "Et vous ?", "quote": "", "debut": 1, "fin": 2}
    return resp(200, {"choices": [{"message": {"content": json.dumps(out)}, "finish_reason": "stop"}]})


@pytest.fixture
def shorts(tmp_path):
    """6 Shorts GTA très vus (texte « TOPCLIP ») et 6 peu vus (« FLOPCLIP »), publiés il y a 5 jours."""
    with db.session() as s:
        v = Video(key=f"calib:{time.time()}", url="u", title="Live GTA 6 de test", status="done")
        s.add(v)
        s.commit()
        s.refresh(v)
        ids = []
        for k in range(12):
            top = k < 6
            ass = tmp_path / f"c{k}_p1.ass"
            word = "TOPCLIP" if top else "FLOPCLIP"
            ass.write_text("[Events]\n" + "\n".join(
                f"Dialogue: 0,0:00:{2 * i:02d}.00,0:00:{2 * i + 2:02d}.00,Default,,0,0,0,,{{\\b1}}{word} phrase {i} "
                f"avec assez de mots pour juger" for i in range(6)), encoding="utf-8")
            c = Clip(video_id=v.id, group=f"g{k}", start=0, end=65, title=f"Clip {k} (1/1)",
                     path=str(ass.with_suffix(".mp4")))
            s.add(c)
            s.commit()
            s.refresh(c)
            s.add(ClipInfo(clip_id=c.id, data=json.dumps({"hook": "Regardez"})))
            # une publication par heure : pas de rafale (les Shorts d'une rafale sont exclus de la référence)
            p = Post(clip_id=c.id, platform="youtube", status="published",
                     published_at=now() - timedelta(days=5, hours=k))
            s.add(p)
            s.commit()
            s.refresh(p)
            s.add(PostStat(post_id=p.id, fetched_at=now(), views=(5000 - k * 100) if top else (20 - k)))
            ids.append(c.id)
        s.commit()
    yield ids
    with db.session() as s:
        for cid in ids:
            for p in s.exec(select(Post).where(Post.clip_id == cid)).all():
                for st in s.exec(select(PostStat).where(PostStat.post_id == p.id)).all():
                    s.delete(st)
                s.delete(p)
            info = s.get(ClipInfo, cid)
            if info:
                s.delete(info)
            s.delete(s.get(Clip, cid))
        s.commit()


@pytest.fixture
def net(monkeypatch):
    """Groq sépare bien nos meilleurs Shorts (4 contre 2), Mistral met 5 partout, Ollama met 6 partout."""
    s = get_settings()
    for name in cloud.SPECS:
        monkeypatch.setattr(s, f"{name}_api_key", "")
        monkeypatch.setattr(s, f"{name}_model", "")
    monkeypatch.setattr(s, "groq_api_key", "gk")
    monkeypatch.setattr(s, "mistral_api_key", "mk")
    monkeypatch.setattr(s, "llm_api_order", "groq,mistral")
    monkeypatch.setattr(s, "llm_api_url", "")
    monkeypatch.setattr(s, "gpu_llm", False)
    monkeypatch.setattr(s, "ollama_url", "http://ollama")
    monkeypatch.setattr(s, "ollama_rate_model", s.ollama_model)
    monkeypatch.setattr(s, "llm_calib", True)
    monkeypatch.setattr(s, "llm_calib_n", 6)
    monkeypatch.setattr(s, "llm_calib_retry_wait", 0)
    monkeypatch.setattr(s, "llm_rubric_mix", 0)
    monkeypatch.setattr(s, "polish", True)
    monkeypatch.setattr(s, "learning", False)
    cloud.reset()
    calibrate.save({})
    calibrate._save_partial({})
    calls = []

    def get(url, headers=None, timeout=None):
        return resp(200, {"data": [{"id": m} for m in MODELS[url.removesuffix("/models")]]})

    def post(url, json=None, headers=None, timeout=None):
        text = json.get("prompt") or json["messages"][0]["content"]
        if url.startswith("http://ollama"):
            calls.append("ollama")
            return resp(200, {"response": __import__("json").dumps({"score": 6, "title": "T", "question": "Q"})})
        name = "groq" if "groq" in url else "mistral"
        calls.append(name)
        if name == "groq":
            return answer(4 if "TOPCLIP" in text else 2)
        return answer(5)

    monkeypatch.setattr(cloud.httpx, "get", get)
    monkeypatch.setattr(cloud.httpx, "post", post)
    monkeypatch.setattr(llm.httpx, "post", post)
    yield calls
    cloud.reset()
    calibrate.save({})


def test_reference_picks_most_and_least_viewed(shorts, monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_calib_n", 6)
    top, flop = calibrate.reference()
    assert len(top) == 6 and len(flop) == 6
    assert all("TOPCLIP" in it["lines"][0][1] for it in top)
    assert all("FLOPCLIP" in it["lines"][0][1] for it in flop)
    assert top[0]["views"] >= top[-1]["views"] > flop[0]["views"]
    assert top[0]["title"] == "Clip 0" and top[0]["hook"] == "Regardez"
    assert "{" not in top[0]["lines"][0][1]  # balises ASS retirées


def test_calibration_end_to_end(shorts, net):
    calls = net
    res = calibrate.run(force=True)
    data = calibrate.load()
    g = data["groq|openai/gpt-oss-120b|rate"]
    assert g["top"] == 4 and g["flop"] == 2 and g["shift"] == 4 and g["ok"]
    assert data["groq|openai/gpt-oss-120b|polish"]["shift"] == 4
    m = data["mistral|mistral-medium-latest|rate"]
    assert m["gap"] == 0 and not m["ok"]  # ne distingue rien : ne notera plus
    loc = data[f"ollama|{get_settings().ollama_model}|rate"]
    assert loc["shift"] == 2 and not loc["ok"]
    assert "groq|openai/gpt-oss-120b|rate" in res and "ne note plus" in res

    # production : la note de Groq est ramenée sur notre échelle (4 brut sur un bon clip → 8)
    calls.clear()
    rated = llm.rate("[1] (0 s) TOPCLIP a\n[2] (3 s) b", "GTA 6", "ollama", cut={"a": 1, "b": 2, "lo": 61, "hi": 75})
    assert rated[0] == 8.0 and calls == ["groq"]
    assert llm.polish("TOPCLIP texte", "Titre")[0] == 8.0

    # Groq en pause : Mistral (écarté) ne note pas, l'IA du serveur prend le relais avec son propre décalage
    cloud._state("groq").pause_until = time.time() + 600
    calls.clear()
    rated = llm.rate("TOPCLIP texte", "GTA 6", "ollama")
    assert calls == ["ollama"] and rated[0] == 8.0
    # … mais Mistral répond toujours aux autres questions (titres, actus)
    calls.clear()
    assert json.loads(llm._ask_ollama("titre ?"))["score"] == 5 and calls == ["mistral"]

    # déjà calibré et récent : rien à refaire
    calls.clear()
    assert calibrate.run() == "rien à recalibrer" and calls == []


def test_adjust_and_switch(monkeypatch):
    calibrate.save({"groq|m|rate": {"shift": 4.0, "ok": True, "at": time.time()},
                    "bad|m|rate": {"shift": 1.0, "ok": False, "at": time.time()}})
    try:
        assert calibrate.adjust("groq|m", "rate", 4.2) == 8.2
        assert calibrate.adjust("groq|m", "polish", 7.5) == 10.0  # relecture pas mesurée : décalage de la note, borné
        assert calibrate.adjust("groq|m", "rate", 0) == 0  # pub : reste 0
        assert calibrate.adjust("autre|m", "rate", 4.2) == 6.7  # pas encore calibrée : médiane des autres (4 et 1)
        assert calibrate.excluded("bad|m") and not calibrate.excluded("groq|m")
        monkeypatch.setattr(get_settings(), "llm_calib", False)
        assert calibrate.adjust("groq|m", "rate", 4.2) == 4.2 and not calibrate.excluded("bad|m")
    finally:
        calibrate.save({})


def test_stale_after_a_week_or_new_model(monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_calib_days", 7)
    ref = calibrate.REF_VERSION
    data = {"groq|m1|rate": {"at": time.time() - 3 * 86400, "ref": ref},
            "groq|m1|polish": {"at": time.time() - 8 * 86400, "ref": ref}}
    assert calibrate.stale("groq|m1", data)  # la plus vieille compte
    data["groq|m1|polish"]["at"] = time.time()
    assert not calibrate.stale("groq|m1", data)
    assert calibrate.stale("groq|m2", data)  # nouveau modèle


def test_relecture_reads_full_clip_text(monkeypatch):
    seen = {}

    def fake(text, title, hook="", guidance="", recent=None):
        seen["text"] = text
        return (8.0, "Titre revu", "Et vous ?")
    monkeypatch.setattr(llm, "polish", fake)
    clip = Clip(video_id=1, group="g", start=0, end=65, title="Titre")
    full = "début " + "x " * 600 + "la chute à la fin"
    curate.polish(clip, {"text": full[:400], "dedupe_text": full, "hook": "h"}, [], "")
    assert seen["text"].endswith("la chute à la fin")


def test_setting_row_is_json():
    calibrate.save({"a|b|rate": {"shift": 1.5, "ok": True, "at": 1}})
    try:
        with db.session() as s:
            assert json.loads(s.get(Setting, calibrate.KEY).value)["a|b|rate"]["shift"] == 1.5
    finally:
        calibrate.save({})


def test_blind_judges_skipped_per_kind_uncalibrated_take_median(net):
    """Une IA calibrée pour noter mais pas pour relire ne relit pas ; une IA pas encore calibrée prend le décalage
    médian des autres."""
    calls = net
    calibrate.save({"groq|openai/gpt-oss-120b|rate": {"shift": 4, "ok": True, "at": time.time()},
                    "groq|openai/gpt-oss-120b|polish": {"shift": 4, "ok": False, "at": time.time()},
                    "x|y|rate": {"shift": 2, "ok": True, "at": time.time()},
                    "x|y|polish": {"shift": 2, "ok": True, "at": time.time()},
                    "z|y|rate": {"shift": 9, "ok": False, "at": time.time()}})  # écartée, mais compte dans la médiane
    assert calibrate.usable("groq|openai/gpt-oss-120b", "rate")
    assert not calibrate.usable("groq|openai/gpt-oss-120b", "polish")
    assert calibrate.usable("mistral|mistral-medium-latest", "polish")  # pas encore calibrée
    assert calibrate.default_shift("rate") == 4 and calibrate.default_shift("polish") == 3
    rated = llm.rate("TOPCLIP texte", "GTA 6", "ollama")
    assert rated[0] == 8.0 and calls == ["groq"]
    calls.clear()
    note = llm.polish("TOPCLIP texte", "Titre")[0]
    assert calls == ["mistral"] and note == 8.0  # Groq sauté pour la relecture ; Mistral 5 brut + 3 (médiane)
    calibrate.save({})
    assert calibrate.adjust("mistral|m", "rate", 5) == 5  # rien de calibré : notes brutes


def test_when_no_judge_tells_good_from_bad_all_still_judge():
    """18/12 : aucune IA ne distinguait nos bons Shorts des mauvais pour la note. Toutes continuent de noter, chacune
    sur notre échelle ; le décalage de l'IA du serveur (bien plus généreuse) ne sert pas aux IA en ligne."""
    t = time.time()
    calibrate.save({"cerebras|g|rate": {"shift": 3.65, "ok": False, "at": t},
                    "munito|d|rate": {"shift": 2.55, "ok": False, "at": t},
                    "ollama|gemma|rate": {"shift": 2.7, "ok": False, "at": t},
                    "ollama|gemma|polish": {"shift": 0.7, "ok": True, "at": t},
                    "cerebras|g|polish": {"shift": 4.35, "ok": False, "at": t},
                    "munito|d|polish": {"shift": 3.35, "ok": False, "at": t}})
    try:
        assert calibrate.usable("cerebras|g", "rate") and calibrate.usable("munito|d", "rate")
        assert not calibrate.usable("cerebras|g", "polish")  # l'IA du serveur relit bien : elle seule relit
        assert calibrate.adjust("cerebras|g", "rate", 4.4) == 8.1
        assert calibrate.default_shift("polish") == pytest.approx(3.85)  # sans le +0,7 de l'IA du serveur
        assert calibrate.adjust("gonka|x", "polish", 4.2) == 8.1
    finally:
        calibrate.save({})


def test_paused_judge_postponed_quickly(shorts, net, monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_calib_max_wait", 180)
    top, flop = calibrate.reference()
    cloud._state("groq").pause_until = time.time() + 600  # quota épuisé
    t = time.time()
    assert calibrate.measure("groq", top, flop) == {}
    assert time.time() - t < 2


def test_interrupted_calibration_resumes(shorts, net, monkeypatch):
    """Quota épuisé au milieu : les notes obtenues sont gardées, la mesure reprend où elle s'était arrêtée."""
    calls = net
    s = get_settings()
    monkeypatch.setattr(s, "llm_calib_local", False)
    monkeypatch.setattr(s, "llm_api_order", "groq")
    n = {"groq": 0}

    def groq(url, json=None, headers=None, timeout=None):
        if "groq" not in url:
            return resp(500, {})
        n["groq"] += 1
        if n["groq"] == 6:  # 6e question : quota épuisé pour 10 min
            return httpx.Response(429, json={}, headers={"retry-after": "600"}, request=httpx.Request("POST", url))
        return answer(4 if "TOPCLIP" in json["messages"][0]["content"] else 2)
    monkeypatch.setattr(cloud.httpx, "post", groq)
    top, flop = calibrate.reference()
    assert calibrate.measure("groq", top, flop) == {}
    part = calibrate._load_partial()
    assert sum(len(v["top"]) + len(v["flop"]) for v in part.values()) == 5
    cloud._state("groq").pause_until = 0  # le quota revient
    res = calibrate.measure("groq", top, flop)
    assert res["groq|openai/gpt-oss-120b|rate"]["shift"] == 4 and res["groq|openai/gpt-oss-120b|rate"]["n"] == [6, 6]
    assert n["groq"] == 24 + 1  # 24 notes en tout (2 consignes × 12 Shorts) + la question refusée, rien de refait
    assert calibrate._load_partial() == {}  # mesure finie : brouillon effacé


def test_blind_judge_kept_when_no_better_one():
    """18/12 : Cerebras seule mesurée, « aveugle » : écartée, la notation retombait sur le petit modèle local non
    calibré. Une IA aveugle n'est écartée que si une autre IA distingue nos bons Shorts des mauvais."""
    t = time.time()
    try:
        calibrate.save({"cerebras|gpt-oss-120b|rate": {"shift": 3.65, "ok": False, "gap": 0.05, "at": t}})
        assert calibrate.usable("cerebras|gpt-oss-120b", "rate")
        calibrate.save({"cerebras|gpt-oss-120b|rate": {"shift": 3.65, "ok": False, "gap": 0.05, "at": t},
                        "gemini|g|rate": {"shift": 2, "ok": False, "gap": 0.3, "at": t}})
        # aucune ne distingue nos Shorts (#119) : toutes notent, chacune sur notre échelle
        assert calibrate.usable("cerebras|gpt-oss-120b", "rate") and calibrate.usable("gemini|g", "rate")
        calibrate.save({"cerebras|gpt-oss-120b|rate": {"shift": 3.65, "ok": False, "gap": 0.05, "at": t},
                        "groq|m|rate": {"shift": 4, "ok": True, "gap": 1.2, "at": t}})
        assert not calibrate.usable("cerebras|gpt-oss-120b", "rate") and calibrate.usable("groq|m", "rate")
    finally:
        calibrate.save({})


def test_calibrated_scale_and_reference_version(monkeypatch):
    t = time.time()
    try:
        calibrate.save({"groq|m|rate": {"shift": 4, "ok": True, "at": t, "ref": calibrate.REF_VERSION}})
        assert calibrate.calibrated("groq|m", "rate")
        assert calibrate.calibrated("ollama|gemma", "rate")  # décalage médian des IA calibrées
        assert calibrate.calibrated("ollama|gemma", "polish")  # repli sur les décalages de notation
        calibrate.save({"ollama|qwen|rate": {"shift": 0.7, "ok": True, "at": t}})
        assert not calibrate.calibrated("ollama|gemma", "polish")  # seule l'IA du serveur mesurée : hors échelle
        calibrate.save({"cerebras|x|rate": {"shift": 3, "ok": False, "at": t}})
        assert calibrate.calibrated("", "rate")  # IA inconnue : notes brutes, comme avant
        # calibrage fait avec l'ancien jeu de référence : refait au déploiement
        assert calibrate.stale("cerebras|x", calibrate.load())
        assert not calibrate.stale("groq|m", {"groq|m|rate": {"at": t, "ref": calibrate.REF_VERSION}})
    finally:
        calibrate.save({})


def test_uncalibrated_polish_does_not_sink_clip(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "polish_average", True)
    monkeypatch.setattr(s, "polish", True)
    info = {"llm": 8.3, "polish_score": 5.1, "polished": True}
    assert curate.note_reason(info, 8)  # relecture sur l'échelle : moyenne 6,7 → recalé
    info["polish_cal"] = False
    assert curate.note_reason(info, 8) == "" and curate.final_note(info) == 8.3
    assert curate.note_reason({**info, "llm": 7.4}, 8)  # la 1re note décide toujours


def test_reference_excludes_bursts_and_ranks_by_period(tmp_path, monkeypatch):
    """Vues relatives à la période : un Short récent à 300 vues (médiane 150) passe devant un vieux à 700 vues
    (médiane 1 000) ; un Short publié 5 min après le précédent (rafale) est écarté."""
    monkeypatch.setattr(get_settings(), "learn_since", "")
    monkeypatch.setattr(get_settings(), "burst_minutes", 20)
    ids = []
    with db.session() as s:
        v = Video(key=f"calib2:{time.time()}", url="u", title="Live GTA 6", status="done")
        s.add(v)
        s.commit()
        s.refresh(v)
        plan = [(20, 0, 1000), (20, 3, 1200), (20, 6, 700), (20, 9, 900),  # vieux : médiane ~950
                (5, 0, 300), (5, 3, 150), (5, 6, 120), (5, 9, 150), (5, 9.08, 50)]  # récents, dernier en rafale
        for k, (days, hours, views) in enumerate(plan):
            ass = tmp_path / f"r{k}.ass"
            ass.write_text("[Events]\n" + "\n".join(
                f"Dialogue: 0,0:00:{2 * i:02d}.00,0:00:{2 * i + 2:02d}.00,Default,,0,0,0,,SHORT{k} phrase {i} avec "
                f"assez de mots pour juger" for i in range(6)), encoding="utf-8")
            c = Clip(video_id=v.id, group=f"r{k}", start=0, end=40, title=f"R{k}", path=str(ass.with_suffix(".mp4")))
            s.add(c)
            s.commit()
            s.refresh(c)
            p = Post(clip_id=c.id, platform="youtube", status="published",
                     published_at=now() - timedelta(days=days, hours=-hours))
            s.add(p)
            s.commit()
            s.refresh(p)
            s.add(PostStat(post_id=p.id, fetched_at=now(), views=views))
            ids.append(c.id)
        s.commit()
    try:
        top, flop = calibrate.reference(n=4)
        allc = [it["clip"] for it in top + flop]
        assert ids[8] not in allc  # rafale écartée
        assert top[0]["clip"] == ids[4]  # 300 vues récentes > 1 200 vues anciennes, en relatif
        assert ids[2] in [it["clip"] for it in flop]  # 700 vues quand la médiane faisait ~950
    finally:
        with db.session() as s:
            for cid in ids:
                for p in s.exec(select(Post).where(Post.clip_id == cid)).all():
                    for st in s.exec(select(PostStat).where(PostStat.post_id == p.id)).all():
                        s.delete(st)
                    s.delete(p)
                s.delete(s.get(Clip, cid))
            s.commit()


def test_pool_factor_counts_only_judges_allowed_to_rate(net, monkeypatch):
    """6 candidats par clip seulement si une IA en ligne a le droit de noter ; sinon l'IA locale (lente) note 3."""
    from app.pipeline import process
    s = get_settings()
    monkeypatch.setattr(s, "llm_pool_factor", 3)
    monkeypatch.setattr(s, "llm_pool_factor_api", 6)
    cloud._state("groq").model = "openai/gpt-oss-120b"
    cloud._state("mistral").model = "mistral-medium-latest"
    t = time.time()
    try:
        assert process.pool_factor(s) == 6
        calibrate.save({"groq|openai/gpt-oss-120b|rate": {"shift": 4, "ok": True, "gap": 2, "at": t},
                        "mistral|mistral-medium-latest|rate": {"shift": 3, "ok": False, "gap": 0, "at": t}})
        cloud._state("groq").pause_until = t + 600  # la seule IA qui sait noter est en pause
        assert process.pool_factor(s) == 3
    finally:
        calibrate.save({})


def test_ai_that_sees_ads_everywhere_is_found_by_calibration(shorts, net, monkeypatch):
    """22/12 : LLM.kiwi prenait presque tout pour de la pub. Le calibrage comptait ça comme « pas de réponse » : elle
    n'était jamais calibrée, donc jamais écartée, et 285 bons moments ont été jetés en une journée."""
    monkeypatch.setattr(get_settings(), "llm_api_order", "groq")
    monkeypatch.setattr(get_settings(), "llm_calib_local", False)
    monkeypatch.setattr(cloud.httpx, "post", lambda url, json=None, **k: resp(200, {"choices": [{"message": {
        "content": '{"pub": true, "score": 1, "title": "T"}'}}]}))
    assert "ne note plus" in calibrate.run(force=True)
    entry = calibrate.load()["groq|openai/gpt-oss-120b|rate"]
    assert entry["blind"] and entry["pub"] == 1.0
    # jamais utilisable, même si aucune autre IA ne distingue nos Shorts, et hors de la médiane des décalages
    assert not calibrate.usable("groq|openai/gpt-oss-120b", "rate")
    assert not calibrate.usable("groq|openai/gpt-oss-120b", "polish")
    calibrate.save({k: v for k, v in calibrate.load().items() if k.endswith("|rate")})
    assert calibrate.default_shift("rate") is None


def test_new_ai_waits_for_its_calibration():
    """22/12 : une IA jamais calibrée jugeait avec tout son quota ; il n'en restait plus pour la calibrer."""
    t = time.time()
    entry = {"shift": 3, "ok": False, "at": t}
    try:
        calibrate.save({"a|m|polish": entry, "b|m|polish": entry, "ollama|g|polish": entry})
        assert calibrate.usable("new|m", "polish")  # trop peu d'IA calibrées pour s'en passer
        calibrate.save({"a|m|polish": entry, "b|m|polish": entry, "c|m|polish": entry})
        assert not calibrate.usable("new|m", "polish") and calibrate.usable("a|m", "polish")
        assert calibrate.usable("new|m", "rate")
    finally:
        calibrate.save({})


def test_reviews_by_a_worthless_ai_are_redone(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "polish", True)
    monkeypatch.setattr(s, "polish_average", True)
    monkeypatch.setattr(s, "publish_min_llm", 8)
    bad = {"llm": 9.0, "polished": True, "polish_score": 6.2, "polish_cal": True, "polish_by": calibrate.WORTHLESS[0]}
    assert curate.note_reason(bad, 8) != ""  # recalé à tort
    info = curate.forget_bad_review(bad)
    assert info == {"llm": 9.0} and curate.note_reason(info, 8) == ""
    good = {**bad, "polish_by": "routeway|m"}
    assert curate.forget_bad_review(good) is good
    clip, video = Clip(video_id=1, group="g", start=0, end=40, title="Il vole un avion GTA 6"), Video(key="k", url="u", title="GTA 6")
    assert curate.publish_block(Post(clip_id=1, platform="youtube"), clip, video, bad) == "En attente de la relecture par l'IA"


def test_blind_second_reading_can_not_refuse_a_clip(monkeypatch):
    """23/12 : l'IA du serveur, qui donne 7,05 à nos meilleurs Shorts et 7,0 aux pires, recalait 31 moments sur 35."""
    s = get_settings()
    for k, v in {"polish": True, "polish_average": True, "publish_min_llm": 8, "llm_calib": True}.items():
        monkeypatch.setattr(s, k, v)
    t = time.time()
    clip = Clip(video_id=1, group="g", start=0, end=40, title="Il vole un avion GTA 6")
    monkeypatch.setattr(llm, "polish", lambda *a, **k: (6.8, "Il rate son décollage GTA 6", ""))
    try:
        calibrate.save({"ollama|gemma|polish": {"shift": 0.95, "ok": False, "at": t},
                        "routeway|m|polish": {"shift": 1.5, "ok": True, "at": t}})
        monkeypatch.setattr(llm, "last_judge", lambda: "ollama|gemma")
        info = curate.polish(clip, {"llm": 8.6, "text": "alors là"}, [], "")
        assert curate.note_reason(info, 8) == "" and curate.final_note(info) == 8.6
        assert info["polished_title"] == "Il rate son décollage GTA 6"  # le titre, lui, est repris
        info = curate.polish(clip, {"llm": 7.6, "text": "alors là"}, [], "")
        assert "trop basse" in curate.note_reason(info, 8)  # le minimum de 8 ne bouge pas
        monkeypatch.setattr(llm, "last_judge", lambda: "routeway|m")  # elle sait trier : elle peut recaler
        assert "relecture" in curate.note_reason(curate.polish(clip, {"llm": 8.6, "text": "alors là"}, [], ""), 8)
    finally:
        calibrate.save({})
