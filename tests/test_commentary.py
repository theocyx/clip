"""Voix qui raconte et commente la scène sur 1 clip sur 4 (essai du 22/12)."""
import re
import subprocess
import wave

import numpy as np
import pytest

from app import experiments, worker
from app.config import get_settings
from app.models import Clip, Video
from app.news.tts import Spoken, word_times
from app.pipeline import cloud, commentary, llm, media, render, subtitles

SAID = ["Bon les gars je vole la voiture du flic", "Attends il me regarde là", "Oh non il sort son arme",
        "Je fonce dans le tunnel", "Mais il me lâche pas lui", "C'est bon je l'ai semé"]


@pytest.fixture(autouse=True)
def reviewer(monkeypatch):
    """Relecture du commentaire par une autre IA : tout est bon, sauf si le test change ces notes."""
    notes = {"intro": 8.0, "milieu": 8.0, "fin": 8.0}
    monkeypatch.setattr(llm, "check_commentary", lambda text, streamer, lines, **k: {x: notes[x] for x in lines
                                                                                     if x in notes})
    monkeypatch.setattr(llm, "last_judge", lambda: "mistral|m")
    cloud.reset()
    yield notes
    cloud.reset()


def segs(step=7.0):
    out = []
    for i, text in enumerate(SAID):
        t = i * step + 1
        ws = text.split()
        out.append({"start": t, "end": t + 3, "text": text,
                    "words": [{"start": t + k * 3 / len(ws), "end": t + (k + 1) * 3 / len(ws), "word": w}
                              for k, w in enumerate(ws)]})
    return out


GOOD = {"intro": "Michou vient de repérer une voiture de police sans surveillance.",
        "milieu": "Là, il aurait mieux fait de rester discret.", "apres": 3,
        "fin": "Franchement, passer sous terre était la meilleure idée possible."}


def fake_speak(dur=2.5, sr=24000, freq=220):
    def speak(sentences, wav, **k):
        wav.parent.mkdir(parents=True, exist_ok=True)
        t = np.arange(int(dur * sr)) / sr
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sr)
            f.writeframes((0.05 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16).tobytes())
        return [Spoken(sentences[0], 0.0, dur, word_times(sentences[0], 0.0, dur))]
    return speak


def test_share_is_stable_and_close_to_one_in_four(monkeypatch):
    monkeypatch.setattr(get_settings(), "comment_share", 0.25)
    picks = [commentary.wanted(f"g{i}") for i in range(2000)]
    assert 0.21 < sum(picks) / 2000 < 0.29
    assert picks == [commentary.wanted(f"g{i}") for i in range(2000)]  # même choix pour les deux versions
    monkeypatch.setattr(get_settings(), "comment_share", 0)
    assert not any(commentary.wanted(f"g{i}") for i in range(200))


@pytest.mark.parametrize("line, why", [
    ("Michou vient de repérer une voiture de police garée là.", ""),
    ("L'idée de Michou était bonne, mais GTA 6 ne pardonne pas.", ""),
    ("Trop court.", "longueur"),
    ("Il est poursuivi par Trevor dans toute la ville.", "nom inconnu (Trevor)"),
    ("Il a déjà volé 12 voitures depuis ce matin.", "chiffre inventé"),
    ("Et là je fonce dans le tunnel comme un malade.", "recopie le streamer"),
    ("He is stealing the car and the police is behind him.", "texte"),
    ("Regarde ça #gta6 c'est vraiment incroyable non", "texte"),
    # 22/12, premier clip commenté : l'IA avait recopié notre consigne, ou parlait au spectateur
    ("tu n'as pas vu l'image", "recopie la consigne"),
    ("T'as toujours des choses à faire.", "parle à quelqu'un"),
    ("Il fonce, va-t-il vraiment semer la police comme ça ?", ""),
    # 24/12 : physique ou origine d'une vraie personne
    ("Ces remarques sur son apparence la laissent visiblement perplexe.", "parle de la personne"),
    ("Il évoque des gens qui le trouvent semblable à une Indienne.", "parle de la personne"),
    ("La voiture a une belle apparence, il la vole aussitôt.", "parle de la personne"),
])
def test_lines_are_checked(line, why):
    assert commentary.problem(line, " ".join(SAID), "Michou vole un flic dans GTA 6 Michou") == why


def test_write_needs_a_real_commentary(monkeypatch):
    monkeypatch.setattr(llm, "commentary", lambda *a, **k: dict(GOOD))
    lines, after, by = commentary.write(segs(), 0, 45, "Michou vole un flic", "Michou")
    assert set(lines) == {"intro", "milieu", "fin"} and after == segs()[2]["end"]
    monkeypatch.setattr(llm, "commentary", lambda *a, **k: {**GOOD, "intro": ""})
    assert commentary.write(segs(), 0, 45, "t", "Michou") == ({}, None, "")
    monkeypatch.setattr(llm, "commentary", lambda *a, **k: {"intro": GOOD["intro"]})
    assert commentary.write(segs(), 0, 45, "t", "Michou") == ({}, None, "")
    monkeypatch.setattr(llm, "commentary", lambda *a, **k: {})  # IA muette
    assert commentary.write(segs(), 0, 45, "t", "Michou") == ({}, None, "")


def test_no_voice_over_a_dialogue_of_the_game(monkeypatch):
    """24/12 : « Fakemonster affronte Jason, qui cherche à revenir vers elle » alors que c'était Lucia qui parlait."""
    asked = []
    monkeypatch.setattr(llm, "commentary", lambda *a, **k: asked.append(1) or dict(GOOD))
    scene = segs()
    scene[1]["text"] = "Jason, je ne te fais plus confiance"
    assert commentary.write(scene, 0, 45, "Lucia rejette Jason", "Michou") == ({}, None, "") and not asked
    assert commentary.write(segs(), 0, 45, "Lucia rejette Jason", "Michou")[0] == {}  # le titre le dit aussi
    assert commentary.write(segs(), 0, 45, "Michou vole un flic", "Michou")[0]


def test_old_voices_are_withdrawn(monkeypatch):
    from app import curate
    clip, video = Clip(id=1, video_id=1, start=0, end=30, title="Michou vole un flic GTA 6"), Video(key="k", url="u", title="GTA 6")
    info = {"llm": 9.0, "text": "gta 6", "comment_text": "Michou vole.", "comment_by": "munito|m"}
    monkeypatch.setattr(get_settings(), "comment_share", 0.25)
    assert "anciennes règles" in curate.reason(clip, video, info, floor=8)
    ok = {**info, "comment_rules": commentary.RULES}
    assert curate.reason(clip, video, ok, floor=8) == ""
    monkeypatch.setattr(get_settings(), "comment_share", 0)  # voix coupée : les clips déjà montés avec ne partent plus
    assert "coupée" in curate.reason(clip, video, ok, floor=8)


def test_copied_instructions_are_never_read(monkeypatch):
    template = [x.split(") : ")[1].split(" ;")[0].strip(".") for x in llm.COMMENT.split("\n- ")[1:]]
    assert len(template) == 3
    for line in template:
        assert commentary.problem(re.sub(r"\s+", " ", line)[:90], " ".join(SAID), "") != ""
    seen = []
    parrot = {"intro": "Le nom du streamer et la situation précise de ce passage", "milieu": GOOD["milieu"],
              "fin": "un avis sur son choix ou sa réaction", "apres": 2}

    def ask(*a, skip=(), **k):
        seen.append(set(skip))
        return dict(GOOD) if skip else parrot
    monkeypatch.setattr(llm, "commentary", ask)
    lines, *_ = commentary.write(segs(), 0, 45, "Michou vole un flic", "Michou")
    assert set(lines) == {"intro", "milieu", "fin"} and seen == [set(), {"mistral"}]  # une autre IA a réécrit
    assert cloud._state("mistral").strikes == 2


def test_another_ai_checks_every_line(monkeypatch, reviewer):
    monkeypatch.setattr(llm, "commentary", lambda *a, **k: dict(GOOD))
    reviewer["milieu"] = 5.0  # vague
    assert set(commentary.write(segs(), 0, 45, "Michou vole un flic", "Michou")[0]) == {"intro", "fin"}
    reviewer["intro"] = 2.0  # inventée : sans intro, pas de voix
    assert commentary.write(segs(), 0, 45, "Michou vole un flic", "Michou") == ({}, None, "")
    reviewer.clear()  # personne pour relire : pas de voix
    assert commentary.write(segs(), 0, 45, "Michou vole un flic", "Michou") == ({}, None, "")


def test_check_question_and_answer(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(llm, "provider", lambda: "ollama")
    asked = {}

    def ask(prompt, **k):
        asked.update(k, prompt=prompt)
        return '{"intro": "8/10", "fin": 3}'
    monkeypatch.setattr(llm, "_ask_ollama", ask)
    got = llm.check_commentary("Je vole la voiture", "Michou", {"intro": "Michou vole.", "fin": "Bien joué."}, skip={"zai"})
    assert got == {"intro": 8.0, "fin": 3.0} and asked["skip"] == {"zai"} and "- fin : Bien joué." in asked["prompt"]
    monkeypatch.setattr(llm, "_ask_ollama", lambda *a, **k: "je ne sais pas")
    assert llm.check_commentary("x", "Michou", {"intro": "y"}) == {}


def test_voice_avoids_the_streamer(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "commentary", lambda *a, **k: dict(GOOD))
    out = tmp_path / "g_p1.mp4"
    lines = commentary.build(segs(), 0, 45, (20, 22), [(0, 45)], "Michou", "Michou", 22.0, out, speak=fake_speak())
    assert [x.text for x in lines] == [GOOD["intro"], GOOD["milieu"], GOOD["fin"]]
    assert lines[0].start < 2 and lines[-1].end <= 47
    assert all(a.end + 1 <= b.start for a, b in zip(lines, lines[1:]))
    # la réaction se place dans un blanc du streamer, après la phrase 3 (temps décalé par l'extrait d'ouverture)
    words = [w for ws in subtitles.words_in_pieces(segs(), [(20, 22), (0, 45)]) for w in ws]
    mid = lines[1]
    assert mid.start >= 2 + segs()[2]["end"]
    assert sum(max(0, min(mid.end, w["end"]) - max(mid.start, w["start"])) for w in words) < 0.3
    assert mid.words[0]["start"] == pytest.approx(mid.start, abs=0.02)
    commentary.clean(out)
    assert not list(tmp_path.glob("*.wav"))


def test_no_voice_when_the_clip_is_too_short_or_the_voice_too_long(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "commentary", lambda *a, **k: dict(GOOD))
    out = tmp_path / "c.mp4"
    assert commentary.build(segs(), 0, 15, None, [(0, 15)], "t", "Michou", None, out, speak=fake_speak()) == []
    assert commentary.build(segs(), 0, 45, None, [(0, 45)], "t", "Michou", None, out, speak=fake_speak(12)) == []
    assert not list(tmp_path.glob("*.wav"))
    # trop de voix avec 3 phrases : la réaction saute, le début et la fin restent
    got = commentary.build(segs(), 0, 45, None, [(0, 45)], "t", "Michou", None, out, speak=fake_speak(7))
    assert [x.text for x in got] == [GOOD["intro"], GOOD["fin"]]


def test_subtitles_follow_the_voice(tmp_path):
    line = commentary.Line(tmp_path / "v.wav", 0.5, 3.0, word_times("Michou repère une voiture", 0.5, 3.0), "x")
    ass = subtitles.build_ass(segs(), 0, 20, "Arial", voice=[line])
    voix = [x for x in ass.splitlines() if ",Voix," in x and x.startswith("Dialogue")]
    subs = [x for x in ass.splitlines() if ",Sub," in x and x.startswith("Dialogue")]
    assert voix and "MICHOU" in voix[0].upper()
    assert all(x.split(",")[1] >= "0:00:03.0" for x in subs)  # rien du streamer pendant la voix
    assert ",Voix," not in "".join(x for x in subtitles.build_ass(segs(), 0, 20, "Arial").splitlines()
                                   if x.startswith("Dialogue"))


def _level(path, freq, t0, t1):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", str(path), "-af",
                          f"bandpass=f={freq}:t=q:w=8", "-f", "f32le", "-ac", "1", "-"], capture_output=True, check=True).stdout
    return float(np.sqrt(np.mean(np.square(np.frombuffer(raw, np.float32)))))


@pytest.mark.parametrize("cuts", [None, [(0, 10), (12, 24)]])
def test_render_with_voice(tmp_path, cuts):
    """Vrai montage : la voix s'entend, le son du live baisse dessous puis revient."""
    src = tmp_path / "s.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=15:d=25", "-f", "lavfi",
                    "-i", "sine=f=1000:r=48000:d=25", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                    "-shortest", str(src)], check=True)
    out = tmp_path / "c.mp4"
    wav = tmp_path / "c_voix_intro.wav"
    fake_speak(3.0)(["Bonjour à tous les amis"], wav)
    commentary._level(wav)
    line = commentary.Line(wav, 5.0, 8.0, [], "x")
    ass = subtitles.build_ass([], 0, 24, "DejaVu Sans", voice=[line])
    render.render(src, 0, 24, ass, out, cuts=cuts, voice=[line])
    assert abs(media.duration(out) - (22 if cuts else 24)) < 0.3
    live, under = _level(out, 1000, 1, 4), _level(out, 1000, 5.5, 7.5)
    assert under < 0.35 * live and _level(out, 1000, 9, 12) > 0.8 * live
    assert _level(out, 220, 5.5, 7.5) > 10 * _level(out, 220, 1, 4)
    assert _level(out, 220, 5.5, 7.5) > under  # la voix passe devant


def test_experiment_is_compared_but_never_generalised(monkeypatch):
    spec = experiments.factors("clip")["comment"]
    assert spec["manual"] and spec["default"] == "off"
    monkeypatch.setattr(experiments, "results", lambda kind, perf=None, **k: (
        {"comment": {"on": [0.9] * 30, "off": [0.3] * 30}} if kind == "clip" else {}))
    for i in range(50):
        assert experiments.choose("clip", rng=__import__("random").Random(i), perf={})["comment"] == "off"
    text = " ".join(experiments.insights({}))
    assert "Voix qui commente" in text and "nettement mieux" in text and "à toi de décider" in text


def test_synthetic_voice_is_announced(monkeypatch):
    clip = Clip(video_id=1, group="g", start=0, end=30, score=1, title="Michou fuit la police GTA 6", path="x")
    video = Video(key="c:1", url="https://twitch.tv/m", title="live GTA 6")
    monkeypatch.setattr(worker, "clip_data", lambda c: {"comment_text": "Michou vole une voiture."})
    desc, tags = worker.description(clip, video)
    assert worker.VOICE_LINE in desc and worker.VOICE_LINE in worker.tiktok_caption(clip, desc, tags)
    monkeypatch.setattr(worker, "clip_data", lambda c: {})
    desc, tags = worker.description(clip, video)
    assert worker.VOICE_LINE not in desc and worker.VOICE_LINE not in worker.tiktok_caption(clip, desc, tags)


def _moment_rendered(monkeypatch, tmp_path, key, fake_render):
    """Un clip monté par process.render_moments avec la voix toujours tirée ; renvoie ses infos enregistrées."""
    import json

    from sqlmodel import select

    from app import db
    from app.models import ClipInfo
    from app.pipeline import highlights, process
    s = get_settings()
    for k, v in {"comment_share": 1.0, "auto_publish": False, "platform_cuts": False, "dedupe": False}.items():
        monkeypatch.setattr(s, k, v)
    monkeypatch.setattr(llm, "commentary", lambda *a, **k: dict(GOOD))
    monkeypatch.setattr("app.news.tts.speak", fake_speak())
    monkeypatch.setattr(render, "render", fake_render)
    monkeypatch.setattr(process, "pick_layout", lambda *a: None)
    monkeypatch.setattr(process, "dressing", lambda *a, **k: process.Dressing())
    monkeypatch.setattr(process, "make_thumbnail", lambda *a, **k: ("", ""))
    monkeypatch.setattr(process, "render_wide_master", lambda *a: "")
    with db.session() as ss:
        v = Video(key=key, url="u", title="live GTA 6", status="downloaded", path=str(tmp_path / "s.mp4"))
        ss.add(v)
        ss.commit()
        vid = v.id
        ss.refresh(v)
        ss.expunge(v)
    m = highlights.Moment(start=0, end=45, score=0.9, features={"streamer": "Michou", "text": " ".join(SAID)},
                          title="Michou sème la police GTA 6", hook="Il fonce")
    assert process.render_moments(v, tmp_path / "s.mp4", segs(), [m]) == 1
    with db.session() as ss:
        clip = ss.exec(select(Clip).where(Clip.video_id == vid)).one()
        assert clip.status == "ready"
        info = json.loads(ss.get(ClipInfo, clip.id).data)
        from pathlib import Path
        assert not list(Path(clip.path).parent.glob("*_voix_*.wav"))
    return info


def test_clip_is_rendered_with_its_voice(monkeypatch, tmp_path):
    seen = []
    info = _moment_rendered(monkeypatch, tmp_path, "voix:ok", lambda *a, **k: seen.append(k.get("voice")))
    assert len(seen[0]) == 3 and seen[0][0].text == GOOD["intro"]
    assert info["comment_text"].startswith(GOOD["intro"]) and info["exp"]["comment"] == "on"
    assert info["comment_by"] == "mistral|m" and info["comment_rules"] == commentary.RULES


def test_clip_is_rendered_without_voice_if_the_mix_fails(monkeypatch, tmp_path):
    def fails_with_voice(*a, **k):
        if k.get("voice"):
            raise RuntimeError("ffmpeg : mélange impossible")
    info = _moment_rendered(monkeypatch, tmp_path, "voix:ko", fails_with_voice)
    assert "comment_text" not in info and "comment" not in info["exp"]
