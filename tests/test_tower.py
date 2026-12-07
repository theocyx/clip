"""Tour gaming : le serveur confie transcription et IA à la tour (tower/clip_tower.py), et reprend la main
si elle se tait. Test de bout en bout avec un vrai serveur HTTP, une fausse whisper-cli et un faux Ollama."""
import importlib.util
import json
import socket
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient

from app import gpu
from app.config import get_settings
from app.models import GpuJob, Video, now
from app.pipeline import llm, transcribe

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("clip_tower", ROOT / "tower" / "clip_tower.py")
tower = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tower)

FAKE_WHISPER = r'''#!/usr/bin/env python3
import json, sys, wave
args = sys.argv[1:]
if "--help" in args:
    print("  -np, --no-prints\n  --prompt PROMPT\n  -sns, --suppress-nst\n  --vad")
    sys.exit(0)
wav, out = args[args.index("-f") + 1], args[args.index("-of") + 1]
with wave.open(wav) as w:
    dur = w.getnframes() / w.getframerate()
segs = []
for i in range(int(dur // 10)):
    a = i * 10000
    # « été » coupé au milieu du « é » entre deux jetons, comme whisper.cpp le fait parfois
    toks = [{"text": "[_BEG_]", "offsets": {"from": a, "to": a}},
            {"text": " Salut", "offsets": {"from": a, "to": a + 500}},
            {"text": ",", "offsets": {"from": a + 500, "to": a + 600}},
            {"text": " \udcc3", "offsets": {"from": a + 1000, "to": a + 1200}},
            {"text": "\udca9té", "offsets": {"from": a + 1200, "to": a + 1800}},
            {"text": "[_TT_90]", "offsets": {"from": a + 1800, "to": a + 1800}}]
    segs.append({"offsets": {"from": a, "to": a + 1800}, "text": " Salut, \udcc3\udca9té", "tokens": toks})
raw = json.dumps({"transcription": segs}, ensure_ascii=False).encode("utf-8", "surrogateescape")
open(out + ".json", "wb").write(raw)
'''


class FakeOllama(BaseHTTPRequestHandler):
    asked = []

    def log_message(self, *a):
        pass

    def _send(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": [{"name": "qwen3.5:9b"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "prompt" in body:
            FakeOllama.asked.append(body)
        self._send({"response": '{"score": 8.1, "title": "grosse IA"}'})


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_wav(path, seconds):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\0\0" * int(seconds * 16000))
    return path


@pytest.fixture(autouse=True)
def _tower_llm_on():
    """Ces tests font répondre l'IA de la tour : l'utilisateur l'a activée dans l'interface (non par défaut)."""
    gpu.set_llm_enabled(True)
    yield
    gpu.set_llm_enabled(False)


@pytest.fixture
def setup(monkeypatch, tmp_path):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "gpu_token", "secret-test")
    monkeypatch.setattr(cfg, "gpu_offline_after", 5)
    monkeypatch.setattr(cfg, "ollama_url", "")
    gpu._presence_file().unlink(missing_ok=True)
    from app.web.main import app
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    oport = free_port()
    ollama = ThreadingHTTPServer(("127.0.0.1", oport), FakeOllama)
    threading.Thread(target=ollama.serve_forever, daemon=True).start()
    cli = tmp_path / "whisper-cli"
    cli.write_text(FAKE_WHISPER.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
    cli.chmod(0o755)
    model = tmp_path / "ggml-large-v3-q5_0.bin"
    model.write_bytes(b"x")
    tcfg = dict(tower.DEFAULTS, server=f"http://127.0.0.1:{port}", token="secret-test", name="TOUR-TEST",
                whisper_cli=str(cli), whisper_model=str(model), ollama_url=f"http://127.0.0.1:{oport}",
                poll_seconds=0.2, chunk_seconds=60)
    yield tcfg
    server.should_exit = True
    ollama.shutdown()
    gpu._presence_file().unlink(missing_ok=True)


def start_tower(tcfg):
    t = tower.Tower(tcfg)
    threading.Thread(target=t.loop, daemon=True).start()
    for _ in range(100):
        if gpu.can("transcribe") and gpu.can("llm"):
            return t
        time.sleep(0.1)
    raise AssertionError(f"la tour ne s'est pas annoncée")


def test_tower_transcribes_and_answers_ai(setup, tmp_path):
    t = start_tower(setup)
    try:
        st = gpu.status()
        caps = {k: v for k, v in st["caps"].items() if k != "render"}
        assert st["name"] == "TOUR-TEST" and caps == {"transcribe": "large-v3-q5_0", "llm": "qwen3.5:9b", "beat": 1}
        wav = make_wav(tmp_path / "audio.wav", 150)
        seen = []
        segs = transcribe.transcribe(wav, tmp_path / "transcript.json", 150, seen.append)
        # 150 s en morceaux d'environ 60 s : une phrase toutes les 10 s de chaque morceau, en temps absolu
        assert len(segs) >= 12 and segs[0]["text"] == "Salut, été"
        assert [w["word"] for w in segs[0]["words"]] == ["Salut,", "été"]
        assert segs[0]["words"][1]["start"] == 1.0 and segs[0]["words"][1]["end"] == 1.8
        assert segs[-1]["start"] > 100 and all(b["start"] >= a["start"] for a, b in zip(segs, segs[1:]))
        assert json.loads((tmp_path / "transcript.json").read_text()) == segs
        assert not transcribe.partial_path(tmp_path / "transcript.json").exists()
        assert not (tmp_path / "gpu_audio.ogg").exists()  # audio envoyé effacé
        assert seen and max(seen) == 100
        # questions à l'IA : c'est le gros modèle de la tour qui répond (le serveur n'a pas d'Ollama ici)
        assert llm.provider() == "ollama"
        out = llm.rate("il saute du pont en voiture", "GTA 6 RP")
        assert out and out[0] == 8.1 and out[1] == "grosse IA"
        assert FakeOllama.asked[-1]["model"] == "qwen3.5:9b" and FakeOllama.asked[-1]["format"] == "json"
        summary = gpu.summary()
        assert summary["online"] and summary["transcribed_24h"] >= 1 and summary["done_24h"] >= 2
    finally:
        t.stopped = True


def test_api_requires_token(setup):
    from app.web.main import app
    c = TestClient(app)
    assert c.post("/api/gpu/poll", json={}).status_code == 401
    assert c.post("/api/gpu/poll", json={}, headers={"Authorization": "Bearer faux"}).status_code == 401
    r = c.post("/api/gpu/poll", json={"name": "x", "caps": {}}, headers={"Authorization": "Bearer secret-test"})
    assert r.status_code == 200 and r.json() == {"job": None, "llm": True}


def test_api_off_without_token(monkeypatch):
    monkeypatch.setattr(get_settings(), "gpu_token", "")
    from app.web.main import app
    r = TestClient(app).post("/api/gpu/poll", json={}, headers={"Authorization": "Bearer "})
    assert r.status_code == 404
    assert not gpu.online() and not gpu.can("llm")


def test_install_files_are_public_with_server_address():
    from app.web.main import app
    c = TestClient(app)
    r = c.get("/tower/install.ps1", headers={"x-forwarded-proto": "https", "host": "debian13.example.ts.net"},
              follow_redirects=False)
    assert r.status_code == 200 and '[string]$Server = "https://debian13.example.ts.net"' in r.text
    assert "__CLIP_SERVER__" not in r.text and "GGML_VULKAN=ON" in r.text
    r = c.get("/tower/clip_tower.py", follow_redirects=False)
    assert r.status_code == 200 and "def run_transcribe" in r.text


def _fake_presence(caps, age=0.0):
    gpu._presence_file().write_text(json.dumps({"name": "T", "seen": time.time() - age, "caps": caps}))


def test_server_takes_over_when_tower_goes_silent(monkeypatch, tmp_path):
    """La tour prend la transcription, envoie un morceau puis se tait : le serveur reprend là où elle en était."""
    cfg = get_settings()
    monkeypatch.setattr(cfg, "gpu_token", "t")
    monkeypatch.setattr(cfg, "gpu_offline_after", 10)
    monkeypatch.setattr(gpu.time, "sleep", lambda s: None)
    _fake_presence({"transcribe": "large-v3"})
    wav = make_wav(tmp_path / "audio.wav", 40)
    out = tmp_path / "transcript.json"
    real_get = gpu.get

    def tower_side(job_id):
        job = real_get(job_id)
        if job.status == "queued":  # la tour prend le calcul et transcrit les 20 premières secondes
            assert gpu.claim("T", ["transcribe"]).id == job_id
            assert gpu.report(job_id, "T", 50, [{"start": 1, "end": 2, "text": "début tour", "words": []}], 20.0)
            from sqlmodel import update
            from app import db
            with db.session() as s:  # … puis plus aucune nouvelle
                s.exec(update(GpuJob).where(GpuJob.id == job_id).values(heartbeat_at=now().replace(year=2020)))
                s.commit()
        return real_get(job_id)

    monkeypatch.setattr(gpu, "get", tower_side)
    starts = []

    class Local:
        def transcribe(self, audio, **k):
            starts.append(len(audio) / 16000)
            from types import SimpleNamespace
            return iter([SimpleNamespace(start=0, end=5, text="suite serveur", words=[])]), None

    monkeypatch.setattr(transcribe, "_get_model", lambda: Local())
    segs = transcribe.transcribe(wav, out, 40)
    assert [s["text"] for s in segs] == ["début tour", "suite serveur"]
    assert segs[1]["start"] == 20.0  # reprise à la position laissée par la tour
    assert starts == [20.0]  # le serveur n'a transcrit que les 20 dernières secondes
    with __import__("app.db", fromlist=["session"]).session() as s:
        job = s.get(GpuJob, max(j.id for j in s.exec(__import__("sqlmodel").select(GpuJob)).all()))
    assert job.status == "lost"
    assert not gpu.report(job.id, "T", 90, [{"start": 30, "end": 31, "text": "trop tard", "words": []}], 40)
    assert "trop tard" not in out.read_text()


def test_tower_off_means_server_does_everything(monkeypatch, tmp_path):
    monkeypatch.setattr(get_settings(), "gpu_token", "t")
    _fake_presence({"transcribe": "large-v3", "llm": "qwen2.5:14b"}, age=3600)
    assert not gpu.online() and not gpu.can("transcribe")
    called = []
    monkeypatch.setattr(gpu, "transcribe", lambda *a, **k: called.append(1))
    from types import SimpleNamespace

    monkeypatch.setattr(transcribe, "_get_model", lambda: SimpleNamespace(
        transcribe=lambda audio, **k: (iter([SimpleNamespace(start=0, end=1, text="local", words=[])]), None)))
    segs = transcribe.transcribe(make_wav(tmp_path / "a.wav", 5), tmp_path / "t.json", 5)
    assert segs[0]["text"] == "local" and not called


def test_ai_question_not_picked_up_falls_back(monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "gpu_token", "t")
    monkeypatch.setattr(cfg, "gpu_llm_pickup", 0)
    monkeypatch.setattr(gpu.time, "sleep", lambda s: None)
    _fake_presence({"llm": "qwen2.5:14b"})
    assert gpu.ask("question", {}, True, 60) is None
    with __import__("app.db", fromlist=["session"]).session() as s:
        jobs = s.exec(__import__("sqlmodel").select(GpuJob).where(GpuJob.kind == "llm")).all()
    assert jobs[-1].status == "lost" and gpu.claim("T", ["llm"]) is None  # la tour ne la prendra plus


def test_vods_wait_for_tower_but_lives_never(monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "gpu_token", "t")
    monkeypatch.setattr(cfg, "gpu_wait_hours", 24)
    _fake_presence({}, age=3600)
    vod = Video(id=99001, key="yt:x", url="u", is_live=False, created_at=now())
    live = Video(id=99002, key="tw:y", url="u", is_live=True, created_at=now())
    old = Video(id=99003, key="yt:z", url="u", is_live=False, created_at=now().replace(year=2020))
    assert gpu.hold(vod) and not gpu.hold(live) and not gpu.hold(old)
    _fake_presence({"transcribe": "large-v3"})
    assert not gpu.hold(vod)  # tour allumée : on traite
    monkeypatch.setattr(cfg, "gpu_wait_hours", 0)
    _fake_presence({}, age=3600)
    assert not gpu.hold(vod)  # réglage par défaut : jamais d'attente


def test_parse_whisper_json_offsets_and_special_tokens():
    raw = json.dumps({"transcription": [
        {"offsets": {"from": 0, "to": 2000}, "text": " Il part.", "tokens": [
            {"text": "[_BEG_]", "offsets": {"from": 0, "to": 0}},
            {"text": " Il", "offsets": {"from": 100, "to": 300}},
            {"text": " par", "offsets": {"from": 400, "to": 700}},
            {"text": "t.", "offsets": {"from": 700, "to": 900}}]},
        {"offsets": {"from": 2000, "to": 2500}, "text": " ", "tokens": []}]}).encode()
    segs = tower.parse_whisper_json(raw, 600)
    assert segs == [{"start": 600.0, "end": 602.0, "text": "Il part.", "words": [
        {"start": 600.1, "end": 600.3, "word": "Il"}, {"start": 600.4, "end": 600.9, "word": "part."}]}]


def test_whisper_command_uses_only_known_options():
    cfg = dict(tower.DEFAULTS, whisper_cli="w", whisper_model="m", vad_model="/nexiste/pas")
    cmd = tower.whisper_cmd(cfg, Path("a.wav"), Path("o"), {"language": "fr", "prompt": "GTA 6"}, "--prompt")
    assert cmd[:2] == ["w", "-m"] and "-ojf" in cmd and cmd[cmd.index("-l") + 1] == "fr"
    assert cmd[cmd.index("--prompt") + 1] == "GTA 6" and "-sns" not in cmd and "--vad" not in cmd
    cmd = tower.whisper_cmd(cfg, Path("a.wav"), Path("o"), {}, "--suppress-nst --no-prints")
    assert "-sns" in cmd and "-np" in cmd and "--prompt" not in cmd


def test_single_instance_lock():
    port = free_port()
    a = tower.single_instance(port)
    assert a is not None and tower.single_instance(port) is None
    a.close()


def test_detect_gpu_from_whisper_log():
    log = ("ggml_vulkan: Found 1 Vulkan devices:\nggml_vulkan: 0 = AMD Radeon RX 6700 XT (AMD proprietary driver) "
           "| uma: 0 | fp16: 1 | warp size: 64\nwhisper_init_with_params_no_state: use gpu = 1\n")
    assert tower.detect_gpu(log) == "AMD Radeon RX 6700 XT (AMD proprietary driver)"
    assert tower.detect_gpu("whisper_init: use gpu = 0\n") == ""


def test_words_drifted_by_vad_are_fitted_back_into_their_sentence():
    words = [{"start": 1300.0, "end": 1300.5, "word": "Il"}, {"start": 1300.6, "end": 1301.4, "word": "part"}]
    seg = gpu._clean_segment({"start": 1200.0, "end": 1201.5, "text": "Il part", "words": words})
    assert seg["words"][0]["start"] == 1200.0 and seg["words"][-1]["end"] <= 1201.5
    assert seg["words"][1]["start"] > seg["words"][0]["start"]
    ok = [{"start": 1200.1, "end": 1200.5, "word": "Il"}]
    assert gpu._clean_segment({"start": 1200.0, "end": 1201.5, "text": "Il", "words": ok})["words"] == ok


def test_ai_question_running_long_is_kept_while_tower_online(monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "gpu_token", "t")
    monkeypatch.setattr(cfg, "gpu_offline_after", 60)
    _fake_presence({"llm": "qwen2.5:14b"})
    real_get, calls = gpu.get, []

    def tower(job_id):
        job = real_get(job_id)
        calls.append(1)
        if job.status == "queued":
            gpu.claim("T", ["llm"])
            from sqlmodel import update
            from app import db
            with db.session() as s:  # chargement du modèle : aucun signe de vie depuis 10 min
                s.exec(update(GpuJob).where(GpuJob.id == job_id).values(heartbeat_at=now().replace(year=2020)))
                s.commit()
        elif len(calls) > 3:
            gpu.finish(job_id, "T", {"response": "ok"})
        return real_get(job_id)

    monkeypatch.setattr(gpu, "get", tower)
    monkeypatch.setattr(gpu.time, "sleep", lambda s: None)
    assert gpu.ask("q", {}, True, 600) == "ok"


# ---------- Montage sur la tour ----------

def _probe(path, entries):
    import subprocess
    return subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries,
                           "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()


def test_tower_renders_short_in_max_quality(setup, tmp_path, monkeypatch):
    import subprocess
    from app.pipeline import render, subtitles
    from app.pipeline.facecam import Box
    monkeypatch.setattr(tower, "HOME", tmp_path / "tour")
    (tmp_path / "tour").mkdir()
    setup["render_preset"] = "ultrafast"  # test rapide ; « slow » en vrai
    t = start_tower(setup)
    try:
        assert gpu.can("render")
        src = tmp_path / "s.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=60:duration=8",
                        "-f", "lavfi", "-i", "sine=duration=8", "-pix_fmt", "yuv420p", "-shortest", str(src)],
                       check=True)
        png = tmp_path / "hook.png"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=1080x200", "-frames:v", "1",
                        str(png)], check=True)
        ass = subtitles.build_ass([], 0, 7, "DejaVu Sans", "", "Test", top=render.split_top(640),
                                  pieces=[(0, 2), (4, 7)])
        for k in range(2):  # 2e Short de la même vidéo : source déjà en cache sur la tour
            out = tmp_path / "o" / f"c{k}.mp4"
            render.render(src, 0, 7, ass, out, overlay=str(png), overlay_seconds=2,
                          cam=Box(0.7, 0.05, 0.25, 0.3), cuts=[(0, 2), (4, 7)], punch=[(1.0, 1.5)], bar=True)
            assert _probe(out, "stream=width,height,r_frame_rate") == "1080,1920,60/1"
        with gpu.db.session() as s:
            jobs = s.exec(gpu.select(GpuJob).where(GpuJob.kind == "render")).all()
        assert [j.status for j in jobs] == ["done", "done"]
        assert json.loads(jobs[0].result)["encoder"] == "libx264"
        assert len(list((tmp_path / "tour" / "cache").iterdir())) == 1
        assert (tmp_path / "tour" / "render" / "fonts" / ".key").exists()
        assert not list((tmp_path / "o").glob("*.tower*"))
        assert gpu.summary()["rendered_24h"] == 2
    finally:
        t.stopped = True


def test_render_falls_back_to_server_when_tower_does_not_take_it(monkeypatch, tmp_path):
    import subprocess
    from app.pipeline import render, subtitles
    monkeypatch.setattr(get_settings(), "gpu_token", "secret-test")
    _fake_presence({"render": "libx264"})
    monkeypatch.setattr(gpu, "RENDER_PICKUP", 1)
    src = tmp_path / "s.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30:duration=3",
                    "-f", "lavfi", "-i", "sine=duration=3", "-pix_fmt", "yuv420p", "-shortest", str(src)], check=True)
    out = tmp_path / "o" / "c.mp4"
    render.render(src, 0, 2, subtitles.build_ass([], 0, 2, "DejaVu Sans", "", "Test"), out)
    assert _probe(out, "stream=r_frame_rate") == "30/1"  # monté par le serveur
    with gpu.db.session() as s:
        job = s.exec(gpu.select(GpuJob).where(GpuJob.kind == "render")).all()[-1]
    assert job.status == "lost"
    gpu._presence_file().unlink(missing_ok=True)


def test_tower_args_placeholders_and_quality(tmp_path):
    src, out = tmp_path / "src.mp4", tmp_path / "o" / "c.mp4"
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "c.ass").write_text("x")
    png = tmp_path / "p.png"
    png.write_bytes(b"x")
    cmd = ["ffmpeg", "-y", "-ss", "0", "-i", str(src), "-ss", "4", "-i", str(src), "-i", str(png),
           "-filter_complex", "[0:v]fps=30[a];color=c=red:s=10x10:r=30[bar];[a],ass=c.ass[v]",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
           "-c:a", "aac", "-b:a", "192k", str(out)]
    args, files = gpu.tower_args(cmd, src, out, out.parent)
    assert args.count("{SRC}") == 2 and "{OUT}" in args and "{VIDEO}" in args and "libx264" not in args
    fc = args[args.index("-filter_complex") + 1]
    assert "fps=60" in fc and ":r=60[" in fc and "ass=c.ass:fontsdir=fonts" in fc
    assert "320k" in args and "in0.png" in args
    assert [n for _, n in files] == ["in0.png", "c.ass"]
    assert tower.video_args(tower.DEFAULTS, "libx264")[:6] == ["-c:v", "libx264", "-preset", "slow", "-crf", "16"]


def test_pretranscribe_only_uses_the_tower(monkeypatch, tmp_path):
    monkeypatch.setattr(get_settings(), "gpu_token", "secret-test")
    _fake_presence({}, age=3600)  # tour éteinte : rien n'est transcrit sur le serveur
    wav = make_wav(tmp_path / "audio.wav", 30)
    called = []
    monkeypatch.setattr(transcribe, "_get_model", lambda: called.append(1))
    assert transcribe.transcribe(wav, tmp_path / "transcript.json", tower_only=True) is None
    assert not called and not (tmp_path / "transcript.json").exists()
    assert transcribe.lock(tmp_path / "transcript.json") is transcribe.lock(tmp_path / "transcript.json")


def test_tower_ai_off_by_default_and_from_the_dashboard(monkeypatch):
    """Sur « non » (défaut) : aucune question à l'IA de la tour, et elle arrête Ollama sans jamais le relancer."""
    monkeypatch.setattr(get_settings(), "gpu_token", "t")
    monkeypatch.setattr(get_settings(), "gpu_offline_after", 10)
    gpu.set_llm_enabled(False)
    _fake_presence({"llm": "qwen2.5:14b", "transcribe": "large-v3"})
    assert not gpu.can("llm") and gpu.can("transcribe")
    from app import db
    with db.session() as s:
        job = GpuJob(kind="llm", status="queued", payload="{}")
        s.add(job)
        s.commit()
        jid = job.id
    assert gpu.claim("T", ["llm"]) is None
    with db.session() as s:
        s.delete(s.get(GpuJob, jid))
        s.commit()
    from app.web.main import app
    TestClient(app).post("/tower/llm", data={"on": "1"}, follow_redirects=False)
    assert gpu.llm_enabled() and gpu.can("llm")
    TestClient(app).post("/tower/llm", data={"on": "0"}, follow_redirects=False)
    assert not gpu.llm_enabled()

    calls = {"stop": 0, "start": 0}
    monkeypatch.setattr(tower, "capabilities", lambda c: {"transcribe": "large-v3", "llm": "qwen2.5:14b"})
    monkeypatch.setattr(tower, "stop_ollama", lambda: calls.__setitem__("stop", calls["stop"] + 1) or True)
    monkeypatch.setattr(tower, "start_ollama", lambda c, **k: calls.__setitem__("start", calls["start"] + 1) or True)
    t = tower.Tower(dict(tower.DEFAULTS, server="https://s", token="t"))
    sent = []
    monkeypatch.setattr(t.srv, "post", lambda path, body: sent.append(body) or {"job": None, "llm": False})
    t.poll()
    assert calls["stop"] == 0  # pas encore la réponse du serveur : rien d'arrêté au démarrage
    t.poll()
    assert "llm" not in sent[-1]["caps"] and calls == {"stop": 1, "start": 0}  # Ollama ouvert à la main : arrêté
    monkeypatch.setattr(t.srv, "post", lambda path, body: sent.append(body) or {"job": None, "llm": True})
    t.poll()  # activé dans l'interface
    t.poll()
    assert sent[-1]["caps"].get("llm") == "qwen2.5:14b" and calls["stop"] == 1


def test_run_llm_sans_reflexion(monkeypatch):
    """Qwen 3.5 réfléchit par défaut : la tour envoie think=false, et redemande sans si le modèle refuse l'option."""
    import io
    import urllib.error
    sent = []

    def fake_open(req, timeout=0):
        body = json.loads(req.data)
        sent.append(body)
        if len(sent) == 1:
            raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, io.BytesIO(b'{"error":"does not support thinking"}'))
        return io.BytesIO(json.dumps({"response": "{}"}).encode())

    monkeypatch.setattr(tower.urllib.request, "urlopen", fake_open)
    out = tower.run_llm({"llm_model": "qwen2.5:14b", "ollama_url": "http://x"}, {"prompt": "p", "json": True})
    assert out == {"response": "{}"} and sent[0]["think"] is False and "think" not in sent[1]
