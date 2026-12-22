"""Rendu vertical 1080x1920 + sous-titres incrustés.

Deux mises en page :
- classique : fond flouté + vidéo centrée ;
- split : facecam du streamer en haut, jeu recadré en bas (si une facecam a été détectée)."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from pathlib import Path

from .. import gpu
from ..config import get_settings

log = logging.getLogger(__name__)
W = 1080
_gpu_broken = False  # passe à True si l'encodage GPU échoue : on reste ensuite sur le CPU


def magazine() -> bool:
    """Habillage « magazine » (app/pipeline/style.py) : jeu en haut, facecam en bas, cartes PNG."""
    return (get_settings().clip_style or "").strip().lower() == "magazine"


def cam_height() -> int:
    """Hauteur de la facecam dans le format split : en bas en style magazine, en haut sinon."""
    s = get_settings()
    return s.mag_cam_height if magazine() else s.split_cam_height


def split_top(cam_h: int) -> int:
    """Décalage de l'accroche en format split : juste sous la facecam."""
    return cam_h - 150


def hook_y(cam, cam_h: int) -> str:
    """Position (expression ffmpeg, h = hauteur de l'image) de l'accroche : à cheval sur la jonction
    facecam / jeu en format split, juste au-dessus de la vidéo centrée en format classique."""
    if cam is not None:
        return f"{cam_h}-h/2"
    return f"{(1920 - 608) // 2 - 24}-h"


def _enable(windows) -> str:
    return "+".join(f"between(t,{a:.2f},{b:.2f})" for a, b in windows)


def _punch(label_in: str, label_out: str, w: int, h: int, windows, zoom: float = 1.15) -> str:
    """Zoom rapide (« punch-in ») sur `windows` : copie recadrée au centre puis agrandie, posée par-dessus."""
    return (f"{label_in}split=2[{label_out}a][{label_out}b];"
            f"[{label_out}b]crop=trunc(iw/{zoom}/2)*2:trunc(ih/{zoom}/2)*2,scale={w}:{h}:flags=lanczos,setsar=1"
            f"[{label_out}z];"
            f"[{label_out}a][{label_out}z]overlay=0:0:enable='{_enable(windows)}'")


def sharpen(amount: float | None = None) -> str:
    """Filtre de netteté après un agrandissement (facecam, jeu recadré) : l'image agrandie paraît floue sinon.
    "" si coupé (SHARPEN=0). Seule la luminance est accentuée (pas de bruit coloré)."""
    a = get_settings().sharpen if amount is None else amount
    return f",unsharp=5:5:{a:.2f}:5:5:0" if a > 0 else ""


def layout_filter(cam=None, cam_h: int = 0, src: str = "[0:v]", punch=None, cam_bottom: bool = False) -> str:
    """punch : fenêtres (début, fin) en temps du clip final où l'on zoome sur la réaction
    (sur la facecam en format split, sur toute l'image sinon).
    cam_bottom : facecam en bas, jeu en haut (style magazine) ; sinon facecam en haut.
    Agrandissements en lanczos (plus net que le bicubique par défaut), fond flou en bilinéaire rapide."""
    if cam is not None:
        cam = _inset(cam)
    if cam is None:
        f = (
            f"{src}split=2[a][b];"
            "[a]scale=1080:1920:force_original_aspect_ratio=increase:flags=fast_bilinear,crop=1080:1920,"
            "boxblur=25:2,eq=brightness=-0.08[bg];"
            "[b]scale=1080:-2:flags=lanczos[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2,fps=30"
        )
        if punch:
            f += "[lay];" + _punch("[lay]", "pz", W, 1920, punch)
        return f
    game_h = 1920 - cam_h
    # le jeu est recadré au centre ; si la facecam déborde dans ce cadre (source 16:9), on le décale
    half = W / (game_h * 16 / 9) / 2
    shift = 0.0
    if cam.x + cam.w / 2 < 0.5:
        shift = max(0.0, cam.x + cam.w + 0.015 - (0.5 - half))  # + marge pour la bordure du cadre
    else:
        shift = -max(0.0, (0.5 + half) - (cam.x - 0.015))
    shift = max(-0.15, min(0.15, shift))
    gx = f"max(0\\,min(in_w-out_w\\,(in_w-out_w)/2+in_w*{shift:.4f}))"
    top = (
        f"{src}split=2[a][b];"
        f"[a]crop=iw*{cam.w:.4f}:ih*{cam.h:.4f}:iw*{cam.x:.4f}:ih*{cam.y:.4f},"
        f"scale={W}:{cam_h}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{cam_h},setsar=1"
        + sharpen()
    )
    if punch:  # le zoom se fait après fps=30 pour que t soit bien celui du clip final
        top += ",fps=30[top0];" + _punch("[top0]", "pz", W, cam_h, punch)
    return (
        top + "[top];"
        f"[b]scale={W}:{game_h}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{game_h}:{gx}:0,setsar=1"
        + sharpen(get_settings().sharpen * 0.6) + "[bot];"
        + ("[bot][top]" if cam_bottom else "[top][bot]") + "vstack=inputs=2,fps=30"
    )


def _inset(cam, margin: float = 0.006):
    """Facecam rognée de quelques pixels : le cadre / la bordure de couleur de l'overlay du streamer disparaît
    et la caméra remplit toute la largeur, sans bord."""
    from dataclasses import replace

    mx = min(margin, cam.w * 0.04)
    my = min(margin * 16 / 9, cam.h * 0.04)
    try:
        return replace(cam, x=cam.x + mx, y=cam.y + my, w=max(0.01, cam.w - 2 * mx), h=max(0.01, cam.h - 2 * my))
    except TypeError:  # pas une dataclass (tests) : zone gardée telle quelle
        return cam


BAR_H = 10
SLIDE = 0.2  # s : durée de l'arrivée des cartes PNG (style magazine)


AUDIO = "loudnorm=I=-14:TP=-1.5:LRA=11"
# Son du fichier envoyé : 48 kHz (fréquence recommandée par YouTube), AAC 192 kb/s
AUDIO_ARGS = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
# Couleurs déclarées en BT.709 (HD) : sans ça certains lecteurs supposent BT.601 et les couleurs virent
COLOR_ARGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]


# Autour de loudnorm : flux remis à 48 kHz et instants recalculés d'après le nombre d'échantillons (le son monté
# est continu depuis 0). Sans ça, sur un clip en plusieurs morceaux (blancs coupés, donc presque tous),
# loudnorm ressortait ses 3 premières secondes de réserve avec des instants tassés (« Non-monotonic DTS ») :
# ~0,6 s de son haché puis ~2,4 s de trou au début du clip, et plus loin un saut de quelques dizaines de ms.
CLEAN_TS = "aresample=48000,asetpts=N/SR/TB"


def loud_chain(afilter: str) -> str:
    return f"{CLEAN_TS},{afilter},{CLEAN_TS}"

FADE = 0.02  # s de fondu à chaque raccord : pas de « clic » quand un blanc est coupé au milieu d'une onde
SYNC = "aresample=async=1:first_pts=0"  # trous du son remplis de silence : son et image restent calés


# Les lives sont enregistrés en MPEG-TS, un format sans index : un « -ss » posé pile au début du morceau tombe
# souvent APRÈS l'image clé précédente, et la durée « -t » est alors comptée depuis la 1re image décodable.
# Résultat : image figée au début du clip (jusqu'à 2 s sur Twitch), vidéo qui déborde après la fin du morceau
# pendant que le son s'arrête (trou de son à chaque coupure de blanc, le son ne colle plus à l'image), et
# décodeur audio relancé sans son contexte (son abîmé sur les premiers instants).
# On ouvre donc la source PREROLL s plus tôt (et un peu plus longtemps), puis trim / atrim découpent le morceau
# exact d'après les instants des images et des échantillons.
PREROLL = 4.0
TAIL_MARGIN = 2.0


def preroll(a: float) -> float:
    return round(min(PREROLL, max(0.0, a)), 3)


def seek_args(src: Path, a: float, b: float) -> list[str]:
    """Entrée ffmpeg du morceau [a, b] de la source : ouverte preroll(a) s plus tôt et lue un peu plus loin,
    le morceau exact étant découpé ensuite par trim_video / trim_audio."""
    p = preroll(a)
    return ["-ss", f"{a - p:.3f}", "-t", f"{b - a + p + TAIL_MARGIN:.3f}", "-i", str(src)]


def trim_video(a: float, b: float) -> str:
    p = preroll(a)
    return f"trim=start={p:.3f}:end={p + b - a:.3f},setpts=PTS-STARTPTS"


def trim_audio(a: float, b: float) -> str:
    p = preroll(a)
    return f"atrim=start={p:.3f}:end={p + b - a:.3f},asetpts=PTS-STARTPTS"


def piece_audio(a: float, b: float) -> str:
    """Son d'un morceau [a, b] de la source : calé sur l'image (trous remplis de silence), découpé à l'échantillon
    près, fondus très courts aux deux bouts (pas de « clic » aux raccords)."""
    dur = b - a
    return (f"{SYNC},{trim_audio(a, b)},"
            f"afade=t=in:d={FADE},afade=t=out:st={max(0.0, dur - FADE):.3f}:d={FADE}")


def video_args(codec: str) -> list[str]:
    """Encodage du fichier envoyé. Les plateformes réencodent derrière : une image propre au départ
    (qp plus bas qu'avant sur le GPU, qui était moins net que le CPU à réglage égal) donne une meilleure image
    finale."""
    s = get_settings()
    if codec.endswith("_vaapi"):
        return ["-c:v", codec, "-qp", str(max(12, s.crf - 1))] + COLOR_ARGS
    return ["-c:v", codec, "-preset", "veryfast", "-crf", str(s.crf), "-pix_fmt", "yuv420p"] + COLOR_ARGS
_LOUD_KEYS = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")


def resolve_codec(codec: str | None = None) -> str:
    """VIDEO_CODEC=auto : encodage par le GPU intégré (VAAPI) s'il est accessible, sinon CPU (libx264)."""
    s = get_settings()
    codec = (codec or s.video_codec or "auto").strip()
    if codec.lower() != "auto":
        return codec
    dev = s.vaapi_device or "/dev/dri/renderD128"
    return "h264_vaapi" if os.access(dev, os.R_OK | os.W_OK) else "libx264"


def audio_filter(measured: dict | None = None) -> str:
    """Son à -14 LUFS (niveau des Shorts / TikTok). Avec une mesure préalable (2 passes), le gain est
    appliqué d'un bloc (linear) : pas d'effet de « pompage » sur les cris et les silences."""
    if not measured:
        return AUDIO
    m = {k: measured[k] for k in _LOUD_KEYS}
    return (AUDIO + f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
            f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")


def measure_loudness(src: Path, pieces: list[tuple[float, float]]) -> dict | None:
    """1re passe de loudnorm sur l'audio seul des morceaux du clip (rapide). None si impossible."""
    try:
        cmd = ["ffmpeg", "-hide_banner", "-nostats"]
        for a, b in pieces:
            cmd += seek_args(src, a, b)
        n = len(pieces)
        heads = [f"{SYNC},{trim_audio(a, b)}" for a, b in pieces]
        chain = ("".join(f"[{i}:a]{h}[m{i}];" for i, h in enumerate(heads)) + "".join(f"[m{i}]" for i in range(n))
                 + f"concat=n={n}:v=0:a=1," if n > 1 else f"[0:a]{heads[0]},")
        cmd += ["-filter_complex", chain + AUDIO + ":print_format=json[a]", "-map", "[a]", "-f", "null", "-"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        found = re.findall(r"\{[^{}]*\}", proc.stderr or "")
        data = json.loads(found[-1]) if found else {}
        if not all(k in data for k in _LOUD_KEYS):
            return None
        if float(data["input_i"]) < -60:  # quasi silencieux : la normalisation simple suffit
            return None
        return data
    except Exception as e:  # la mesure ne doit jamais empêcher le rendu
        log.debug("Mesure du volume impossible : %s", e)
        return None


DUCK_RAMP = 0.2  # s : le son du live descend et remonte en douceur autour de la voix


def voice_mix(voice: list, first: int) -> str:
    """Suite de la chaîne du son du live : baissé pendant chaque phrase de la voix off (entrées `first`, first+1…),
    puis mélangé avec elle, sans saturer."""
    from ..news.montage import VOICE_FX

    r, low = DUCK_RAMP, min(1.0, max(0.0, get_settings().comment_duck))
    near = "+".join(f"clip(min((t-{v.start - r:.2f})/{r},({v.end + r:.2f}-t)/{r}),0,1)" for v in voice)
    out = f",aformat=channel_layouts=stereo,asetnsamples=n=512,volume='1-{1 - low:.2f}*min(1,{near})':eval=frame[live];"
    for k, v in enumerate(voice):
        out += (f"[{first + k}:a]aresample=48000,{VOICE_FX},volume=3dB,aformat=channel_layouts=stereo,"
                f"adelay={round(max(0.0, v.start) * 1000)}:all=1[vo{k}];")
    return (out + "[live]" + "".join(f"[vo{k}]" for k in range(len(voice)))
            + f"amix=inputs={len(voice) + 1}:duration=first:normalize=0,alimiter=limit=0.84:level=0,{CLEAN_TS}")


def build_cmd(src: Path, start: float, end: float, ass_name: str, out: Path, codec: str | None = None,
              overlay: str = "", overlay_seconds: float = 0, cam=None,
              teaser: tuple[float, float] | None = None, cuts: list[tuple[float, float]] | None = None,
              punch: list[tuple[float, float]] | None = None, bar: bool = False,
              loud: dict | None = None, extras: list | None = None, voice: list | None = None) -> list[str]:
    """overlay : image PNG 1080 px de large (accroche avec emojis) posée en haut, sur `overlay_seconds` s (0 = tout).

    cam : zone de la facecam (facecam.Box) pour le format split, None = format classique.
    teaser : (début, fin) d'un court extrait montré en ouverture, avant le clip (« cold open »).
    cuts : morceaux du clip gardés (blancs coupés), par défaut [(start, end)].
    punch : fenêtres de zoom (temps du clip final). bar : barre de progression en haut.
    loud : mesure du volume (measure_loudness) pour une normalisation en 2 passes.
    extras : cartes PNG 1080 px de large (titre, message du chat, crédit…) [(chemin, y, début, fin[, glisse])],
    centrées, qui arrivent en glissant de quelques pixels vers le haut (sauf glisse=False).
    voice : phrases de la voix off (commentary.Line : wav, start, end), son du live baissé dessous."""
    s = get_settings()
    codec = resolve_codec(codec)
    afilter = audio_filter(loud)
    body = cuts or [(start, end)]
    pieces = ([teaser] if teaser else []) + list(body)
    total = sum(b - a for a, b in pieces)
    n = len(pieces)
    vf = ""
    src_v = "[0:v]"
    if n > 1:  # morceaux bout à bout (extrait d'ouverture, clip sans les blancs), son calé et raccords sans clic
        vf = "".join(f"[{i}:a]{piece_audio(a, b)}[pa{i}];" for i, (a, b) in enumerate(pieces))
        vf += "".join(f"[{i}:v]{trim_video(a, b)}[pv{i}];" for i, (a, b) in enumerate(pieces))
        vf += "".join(f"[pv{i}][pa{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[cv][ca];"
        src_v = "[cv]"
    else:
        vf = f"[0:v]{trim_video(*pieces[0])}[sv];"
        src_v = "[sv]"
    mag = magazine()
    vf += layout_filter(cam, cam_height(), src_v, punch, cam_bottom=mag)
    if teaser:  # court flash blanc pour marquer le retour au début
        t0 = teaser[1] - teaser[0]
        vf += f",drawbox=c=white@0.7:t=fill:enable='between(t,{t0:.2f},{t0 + 0.12:.2f})'"
    if overlay:
        enable = f":enable='lte(t,{overlay_seconds:.2f})'" if overlay_seconds > 0 else ""
        vf += f"[base];[base][{n}:v]overlay=0:{hook_y(cam, cam_height())}:format=auto{enable}"
    extras = [e for e in (extras or []) if e and e[0] and e[3] > e[2]]
    for k, (_, y, t0, t1, *opt) in enumerate(extras):
        idx = n + (1 if overlay else 0) + k
        slide = opt[0] if opt else True  # 5e valeur facultative : False = posée sans glisser (1re image)
        ye = f"{int(y)}+36*max(0,1-(t-{t0:.2f})/{SLIDE})" if slide else str(int(y))
        vf += (f"[x{k}];[x{k}][{idx}:v]overlay=x=(W-w)/2:y='{ye}':format=auto"
               f":enable='between(t,{t0:.2f},{t1:.2f})'")
    if bar and total > 0:
        vf += (f"[pb];color=c=0x00E5FF:s={W}x{BAR_H}:r=30[bar];"
               f"[pb][bar]overlay=x='-W+W*t/{total:.2f}':y=0:shortest=1")
    vf += f",ass={ass_name}"
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if codec.endswith("_vaapi"):
        cmd += ["-vaapi_device", s.vaapi_device or "/dev/dri/renderD128"]
        vf += ",format=nv12,hwupload"
    for a, b in pieces:
        cmd += seek_args(src, a, b)
    if overlay:
        cmd += ["-i", overlay]
    for e in extras:
        cmd += ["-i", str(e[0])]
    if voice:
        first = n + (1 if overlay else 0) + len(extras)
        for v in voice:
            cmd += ["-i", str(v.wav)]
        live = "[ca]" if n > 1 else f"[0:a]{piece_audio(*pieces[0])},"
        cmd += ["-filter_complex", vf + f"[v];{live}{loud_chain(afilter)}{voice_mix(voice, first)}[a]",
                "-map", "[v]", "-map", "[a]"]
    elif n > 1:
        cmd += ["-filter_complex", vf + f"[v];[ca]{loud_chain(afilter)}[a]", "-map", "[v]", "-map", "[a]"]
    else:
        cmd += ["-filter_complex", vf + "[v]",
                "-map", "[v]", "-map", "0:a:0?"]
    cmd += video_args(codec)
    cmd += AUDIO_ARGS + ([] if n > 1 or voice else ["-af", f"{piece_audio(*pieces[0])},{loud_chain(afilter)}"])
    cmd += ["-movflags", "+faststart", str(out)]
    return cmd


def render(src: Path, start: float, end: float, ass_text: str, out: Path, overlay: str = "",
           overlay_seconds: float = 0, cam=None, teaser: tuple[float, float] | None = None,
           cuts=None, punch=None, bar: bool = False, extras: list | None = None,
           voice: list | None = None) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    ass_name = out.stem + ".ass"
    (out.parent / ass_name).write_text(ass_text, encoding="utf-8")
    global _gpu_broken
    codec = resolve_codec()
    if codec.endswith("_vaapi") and _gpu_broken:
        codec = "libx264"
    pieces = ([teaser] if teaser else []) + list(cuts or [(start, end)])
    loud = measure_loudness(src.resolve(), pieces)
    ov = (overlay, overlay_seconds, cam, teaser, cuts, punch, bar, loud, extras, voice)
    if gpu.can("render"):  # tour gaming allumée : montage en qualité maximale (60 i/s, encodage lent et fin)
        cmd = build_cmd(src.resolve(), start, end, ass_name, out.resolve(), "libx264", *ov)
        if gpu.render(cmd, src.resolve(), out.resolve(), out.parent.resolve()):
            return out
    proc = _run(src, start, end, ass_name, out, codec, *ov)
    if proc.returncode != 0 and codec.endswith("_vaapi"):
        log.warning("Encodage GPU impossible, passage au CPU (libx264) : %s", proc.stderr.strip()[-300:])
        _gpu_broken = True
        proc = _run(src, start, end, ass_name, out, "libx264", *ov)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg : {proc.stderr[-800:]}")
    return out


RENDER_TIMEOUT = 1800  # s : au-delà, un montage ffmpeg est considéré comme figé (pilote GPU bloqué, etc.)


def run_ffmpeg(cmd: list[str], cwd: Path, timeout: float = RENDER_TIMEOUT) -> subprocess.CompletedProcess:
    """Lance ffmpeg avec un délai max. Un ffmpeg figé (vu le 11/12 : bloqué sur un futex, 0 % CPU) bloquait tout le
    fil de rendu : il est tué au bout de `timeout` s et l'échec est rendu comme un code retour non nul."""
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        log.warning("ffmpeg arrêté au bout de %.0f s (figé ?) : %s", timeout, " ".join(map(str, cmd))[-300:])
        return subprocess.CompletedProcess(cmd, -9, "", f"ffmpeg arrêté : délai de {timeout:.0f} s dépassé")


def _run(src: Path, start: float, end: float, ass_name: str, out: Path, codec: str, overlay: str = "",
         overlay_seconds: float = 0, cam=None, teaser=None, cuts=None, punch=None, bar=False, loud=None,
         extras=None, voice=None):
    cmd = build_cmd(src.resolve(), start, end, ass_name, out.resolve(), codec, overlay, overlay_seconds, cam, teaser,
                    cuts, punch, bar, loud, extras, voice)
    return run_ffmpeg(cmd, out.parent)


# ---------- Version 16:9 plein écran (vidéo de la semaine) ----------

WIDE_W, WIDE_H = 1920, 1080


def wide_cmd(src: Path, pieces: list[tuple[float, float]], ass_name: str, out: Path, codec: str | None = None,
             loud: dict | None = None) -> list[str]:
    """Le moment tel qu'il était dans le live (16:9, facecam du streamer à sa place), blancs coupés comme le Short,
    sans habillage de Short, sous-titres 16:9 en bas. Sert à la vidéo de la semaine (plein écran)."""
    s = get_settings()
    codec = resolve_codec(codec)
    afilter = audio_filter(loud)
    n = len(pieces)
    if n > 1:
        vf = "".join(f"[{i}:a]{piece_audio(a, b)}[pa{i}];" for i, (a, b) in enumerate(pieces))
        vf += "".join(f"[{i}:v]{trim_video(a, b)}[pv{i}];" for i, (a, b) in enumerate(pieces))
        vf += "".join(f"[pv{i}][pa{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[cv][ca];[cv]"
    else:
        vf = f"[0:v]{trim_video(*pieces[0])},"
    vf += (f"scale={WIDE_W}:{WIDE_H}:force_original_aspect_ratio=decrease:flags=lanczos,"
           f"pad={WIDE_W}:{WIDE_H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30")
    if ass_name:
        vf += f",ass={ass_name}"
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if codec.endswith("_vaapi"):
        cmd += ["-vaapi_device", s.vaapi_device or "/dev/dri/renderD128"]
        vf += ",format=nv12,hwupload"
    for a, b in pieces:
        cmd += seek_args(src, a, b)
    if n > 1:
        cmd += ["-filter_complex", vf + f"[v];[ca]{loud_chain(afilter)}[a]", "-map", "[v]", "-map", "[a]"]
    else:
        cmd += ["-filter_complex", vf + "[v]", "-map", "[v]", "-map", "0:a:0?"]
    cmd += video_args(codec)
    cmd += AUDIO_ARGS + ([] if n > 1 else ["-af", f"{piece_audio(*pieces[0])},{loud_chain(afilter)}"])
    cmd += ["-movflags", "+faststart", str(out)]
    return cmd


def render_wide(src: Path, pieces: list[tuple[float, float]], ass_text: str, out: Path) -> Path:
    """Rend la version 16:9 (GPU si possible, sinon CPU). Lève RuntimeError si ffmpeg échoue."""
    global _gpu_broken
    out.parent.mkdir(parents=True, exist_ok=True)
    ass_name = ""
    if ass_text:
        ass_name = out.stem + ".ass"
        (out.parent / ass_name).write_text(ass_text, encoding="utf-8")
    codec = resolve_codec()
    if codec.endswith("_vaapi") and _gpu_broken:
        codec = "libx264"
    loud = measure_loudness(src.resolve(), pieces)

    def run(c: str):
        return run_ffmpeg(wide_cmd(src.resolve(), pieces, ass_name, out.resolve(), c, loud), out.parent)

    proc = run(codec)
    if proc.returncode != 0 and codec.endswith("_vaapi"):
        _gpu_broken = True
        proc = run("libx264")
    if ass_name:
        (out.parent / ass_name).unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg (16:9) : {proc.stderr[-600:]}")
    return out
