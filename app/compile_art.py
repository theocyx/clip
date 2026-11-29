"""Habillage de la vidéo de la semaine (compilation 16:9) :

- panneaux autour du Short : rang en grand (couleur du podium), photo et pseudo du streamer, titre du moment
  (mots clés en jaune), points du compte à rebours (où on en est, combien il en reste) ;
- carte numérotée animée avant chaque moment : flash, bande de couleur qui balaie l'écran, « #7 » qui claque
  (léger rebond), photo du streamer qui monte ; « LE PODIUM » et « LE NUMÉRO 1 » plus longues ;
- carte titre de l'ouverture (« TOP 15 », photos des streamers qui apparaissent une à une) ;
- carte de fin (préféré en commentaire, abonnement, prochain TOP, merci aux streamers) ;
- miniature 1280x720 : « TOP 15 » en très gros, accroche du n° 1, facecam encadrée.

Tout est dessiné avec Pillow puis envoyé à ffmpeg image par image (pas de fichier par image). Aucune marque ni
contenu repris : seulement des codes de mise en forme."""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from .pipeline import style
from .pipeline.style import WHITE, YELLOW

log = logging.getLogger(__name__)

W, H = 1920, 1080
FPS = 30
FG_W = 608  # Short vertical 1080x1920 ramené à 1080 px de haut
SIDE = (W - FG_W) // 2
GREY = (125, 125, 135)
DARK = (16, 16, 22)
# couleurs du podium, puis une couleur par rang
GOLD, SILVER, BRONZE = YELLOW, (214, 220, 232), (236, 140, 62)
CYCLE = [(64, 222, 96), (255, 92, 170), (80, 200, 255), (255, 64, 64), (180, 120, 255), (255, 150, 30)]

# mêmes réglages d'encodage pour toutes les parties : elles sont mises bout à bout sans réencodage
VIDEO_ARGS = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-g", "60", "-pix_fmt", "yuv420p"]
AUDIO_ARGS = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
MUX_ARGS = ["-video_track_timescale", "15360", "-movflags", "+faststart"]


def accent(rank: int) -> tuple[int, int, int]:
    return {1: GOLD, 2: SILVER, 3: BRONZE}.get(rank, CYCLE[rank % len(CYCLE)])


def ease_out_back(p: float, k: float = 1.70158) -> float:
    p = min(1.0, max(0.0, p)) - 1
    return 1 + (k + 1) * p ** 3 + k * p ** 2


def ease_out_cubic(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return 1 - (1 - p) ** 3


def _nice(cmd: list[str]) -> list[str]:
    return (["nice", "-n", "15"] + cmd) if shutil.which("nice") else cmd


# ---------- briques de dessin ----------

def text_sprite(text: str, size: int, fill, stroke: int = 8, shadow: int = 16, weight: str = "black"):
    """Texte RGBA découpé au plus juste, contour noir et ombre portée floue."""
    from PIL import Image, ImageDraw, ImageFilter

    fnt = style.font(size, weight)
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    l, t, r, b = probe.textbbox((0, 0), text, font=fnt, stroke_width=stroke)
    m = shadow + 12
    img = Image.new("RGBA", (r - l + 2 * m, b - t + 2 * m), (0, 0, 0, 0))
    if shadow:
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((m - l, m - t + shadow // 2), text, font=fnt, fill=(0, 0, 0, 210),
                                stroke_width=stroke + 2, stroke_fill=(0, 0, 0, 210))
        img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(shadow / 2)))
    ImageDraw.Draw(img).text((m - l, m - t), text, font=fnt, fill=tuple(fill) + (255,), stroke_width=stroke,
                             stroke_fill=(0, 0, 0, 255))
    return img


def ring_avatar(img, size: int, ring_color=None):
    """Photo ronde avec anneau (dégradé violet-rose, ou couleur du rang)."""
    from PIL import Image, ImageDraw

    ring = max(4, size // 18)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    if ring_color:
        disc = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        ImageDraw.Draw(disc).ellipse((0, 0, size - 1, size - 1), fill=tuple(ring_color) + (255,))
    else:
        disc = style._circle(style._gradient((size, size), style.PINK, style.PURPLE), size)
    out.alpha_composite(disc)
    inner = size - 2 * ring
    out.alpha_composite(style._circle(img, inner), (ring, ring))
    return out


def name_tag(name: str, avatar, color=None, size: int = 120, font_size: int = 46):
    """Photo ronde + pseudo à côté, pour les cartes et panneaux. None si pas de nom."""
    from PIL import Image

    if not name:
        return None
    av = ring_avatar(avatar if avatar is not None else style.initials_avatar(name, size), size, color)
    txt = text_sprite(name, font_size, WHITE, stroke=4, shadow=10)
    gap = 14
    out = Image.new("RGBA", (av.width + gap + txt.width, max(av.height, txt.height)), (0, 0, 0, 0))
    out.alpha_composite(av, (0, (out.height - av.height) // 2))
    out.alpha_composite(txt, (av.width + gap, (out.height - txt.height) // 2))
    return out


def backdrop(img, tint=None):
    """Fond 1920x1080 : image du moment très floutée et assombrie (dégradé sombre si pas d'image)."""
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps

    if img is None:
        base = style._gradient((W, H), DARK, tuple(int(c * 0.35) for c in (tint or style.PURPLE)), horizontal=False)
        return base.convert("RGB")
    base = ImageOps.fit(img.convert("RGB"), (W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(7))
    base = base.resize((W, H), Image.BILINEAR)
    base = ImageEnhance.Brightness(ImageEnhance.Color(base).enhance(1.2)).enhance(0.42)
    return base


def zoomed(base, scale: float):
    """Lent zoom avant sur le fond (la carte ne paraît jamais figée)."""
    from PIL import Image

    if scale <= 1.0001:
        return base.copy()
    cw, ch = W / scale, H / scale
    x0, y0 = (W - cw) / 2, (H - ch) / 2
    return base.resize((W, H), Image.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch))


def band_layer(color, cy: int, height: int, progress: float, skew: int = 120):
    """Bande de couleur penchée qui balaie l'écran de gauche à droite (progress 0 → 1)."""
    from PIL import Image, ImageDraw

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if progress <= 0:
        return layer
    right = -skew + (W + 2 * skew) * ease_out_cubic(progress)
    top, bottom = cy - height // 2, cy + height // 2
    ImageDraw.Draw(layer).polygon([(-skew, bottom), (0, top), (right + skew, top), (right, bottom)],
                                  fill=tuple(color) + (235,))
    return layer


def scaled(sprite, k: float, angle: float = 0.0, alpha: float = 1.0):
    from PIL import Image

    k = max(0.05, k)
    img = sprite.resize((max(1, round(sprite.width * k)), max(1, round(sprite.height * k))), Image.BICUBIC)
    if abs(angle) > 0.05:
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True)
    if alpha < 0.999:
        a = img.getchannel("A").point(lambda v: round(v * max(0.0, alpha)))
        img.putalpha(a)
    return img


def paste_center(canvas, sprite, cx: float, cy: float) -> None:
    canvas.alpha_composite(sprite, (round(cx - sprite.width / 2), round(cy - sprite.height / 2)))


def flash(canvas, i: int) -> None:
    """Flash blanc sur les 4 premières images (coupe nette et énergique)."""
    from PIL import Image

    levels = (0.85, 0.55, 0.28, 0.1)
    if i < len(levels):
        canvas.alpha_composite(Image.new("RGBA", canvas.size, (255, 255, 255, round(255 * levels[i]))))


# ---------- encodage ----------

def encode(frame: Callable[[int], object], n: int, out: Path) -> Path:
    """Encode `n` images (fonction n° → image PIL RGB, ou None = même image que la précédente) en MP4 avec une
    piste son muette (mêmes réglages que les moments : assemblage sans réencodage)."""
    dur = n / FPS
    cmd = _nice(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                 "-r", str(FPS), "-i", "-", "-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
                 "-map", "0:v", "-map", "1:a", "-t", f"{dur:.3f}", *VIDEO_ARGS, *AUDIO_ARGS, *MUX_ARGS, str(out)])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    last = b""
    try:
        for i in range(n):
            img = frame(i)
            if img is not None:
                last = img.convert("RGB").tobytes()
            proc.stdin.write(last)
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode(errors="replace")
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg (carte animée) : {err[-400:]}")
    return out


# ---------- cartes animées ----------

def bumper(label: str, sub: str, name: str, avatar, still, color, seconds: float, out: Path) -> Path:
    """Carte avant un moment : flash, bande de couleur, « #7 » qui claque avec un léger rebond, pseudo qui monte."""
    n = max(6, round(seconds * FPS))
    base = backdrop(still, color)
    num = text_sprite(label, 380 if len(label) <= 3 else 300, color, stroke=14, shadow=24)
    top = text_sprite(sub.upper(), 70, WHITE, stroke=6, shadow=12) if sub else None
    who = name_tag(name, avatar, color, size=130, font_size=54)
    cy = H // 2 - (30 if who else 0)

    def frame(i: int):
        t = i / FPS
        img = zoomed(base, 1 + 0.06 * i / max(1, n - 1)).convert("RGBA")
        img.alpha_composite(band_layer(color, cy, 300, t / 0.28))
        p = t / 0.32
        k = 1 + 1.25 * (1 - ease_out_back(p))
        paste_center(img, scaled(num, k, -9 * (1 - ease_out_cubic(p)), min(1.0, t / 0.08)), W / 2, cy)
        if top is not None and t >= 0.1:
            q = ease_out_cubic((t - 0.1) / 0.3)
            paste_center(img, scaled(top, 1, 0, q), W / 2, cy - num.height / 2 - 10 - 40 * (1 - q))
        if who is not None and t >= 0.16:
            q = ease_out_cubic((t - 0.16) / 0.32)
            paste_center(img, scaled(who, 1, 0, q), W / 2, cy + num.height / 2 + 40 + 60 * (1 - q))
        flash(img, i)
        return img.convert("RGB")

    return encode(frame, n, out)


def title_card(big: str, tag: str, line: str, people: list[tuple[object, str]], still, seconds: float,
               out: Path) -> Path:
    """Carte titre de l'ouverture : « TOP 15 » qui claque, étiquette « GTA 6 », sous-titre, photos des streamers
    qui apparaissent une à une."""
    n = max(6, round(seconds * FPS))
    base = backdrop(still, YELLOW)
    big_s = text_sprite(big, 300, YELLOW, stroke=14, shadow=26)
    tag_s = text_sprite(tag.upper(), 76, WHITE, stroke=6, shadow=12) if tag else None
    line_s = text_sprite(line.upper(), 58 if len(line) <= 40 else 46, WHITE, stroke=5, shadow=12) if line else None
    avs = [ring_avatar(img if img is not None else style.initials_avatar(nm, 150), 150) for img, nm in people[:6]]
    cy = H // 2 - 90

    def frame(i: int):
        t = i / FPS
        img = zoomed(base, 1 + 0.05 * i / max(1, n - 1)).convert("RGBA")
        img.alpha_composite(band_layer(style.PURPLE, cy, 330, t / 0.3))
        p = t / 0.35
        paste_center(img, scaled(big_s, 1 + 1.3 * (1 - ease_out_back(p)), 0, min(1.0, t / 0.1)), W / 2, cy)
        if tag_s is not None and t >= 0.12:
            q = ease_out_cubic((t - 0.12) / 0.3)
            paste_center(img, scaled(tag_s, 1, 0, q), W / 2, cy - big_s.height / 2 - 20 * q)
        if line_s is not None and t >= 0.3:
            q = ease_out_cubic((t - 0.3) / 0.35)
            paste_center(img, scaled(line_s, 1, 0, q), W / 2, cy + big_s.height / 2 + 10 + 30 * (1 - q))
        if avs:
            gap = 30
            total = sum(a.width for a in avs) + gap * (len(avs) - 1)
            x = (W - total) / 2
            for j, a in enumerate(avs):
                t0 = 0.55 + 0.1 * j
                if t >= t0:
                    k = ease_out_back((t - t0) / 0.3)
                    paste_center(img, scaled(a, k), x + a.width / 2, H - 150)
                x += a.width + gap
        flash(img, i)
        return img.convert("RGB")

    return encode(frame, n, out)


def outro(big: str, lines: list[str], people: list[tuple[object, str]], still, seconds: float, out: Path) -> Path:
    """Carte de fin : grosse question à gauche, appels (commentaire, abonnement, prochain TOP) qui arrivent un par
    un, et « MERCI À » avec les photos des streamers à droite."""
    from PIL import Image

    n = max(6, round(seconds * FPS))
    base = backdrop(still, style.PURPLE)
    text_w = 860 if people else 1500

    def fit(sprite):
        return scaled(sprite, text_w / sprite.width) if sprite.width > text_w else sprite

    big_s = fit(text_sprite(big, 120, YELLOW, stroke=8, shadow=18))
    line_s = [fit(text_sprite(txt.upper(), 50, WHITE, stroke=5, shadow=12)) for txt in lines[:3]]
    thanks = text_sprite("MERCI À", 46, YELLOW, stroke=4, shadow=10) if people else None
    cells = []
    for img, nm in people[:8]:
        av = ring_avatar(img if img is not None else style.initials_avatar(nm, 140), 140)
        label = text_sprite(nm[:14], 30, WHITE, stroke=3, shadow=6, weight="bold")
        cell = Image.new("RGBA", (max(av.width, label.width), av.height + label.height), (0, 0, 0, 0))
        cell.alpha_composite(av, ((cell.width - av.width) // 2, 0))
        cell.alpha_composite(label, ((cell.width - label.width) // 2, av.height - 6))
        cells.append(cell)
    cols = min(4, len(cells)) or 1
    cw = (max(c.width for c in cells) + 30) if cells else 0
    ch = (max(c.height for c in cells) + 36) if cells else 0
    rows = (len(cells) + cols - 1) // cols
    gx0 = 1010 + (870 - cols * cw) / 2  # grille centrée dans la moitié droite
    gy0 = (H - rows * ch) / 2 + 30
    block = big_s.height + 10 + sum(s.height + 6 for s in line_s)
    ty0 = round((H - block) / 2)
    still_from = round(2.2 * FPS)
    cache: dict[str, object] = {}

    def frame(i: int):
        if i > still_from and "img" in cache:
            return None
        t = i / FPS
        img = base.copy().convert("RGBA")
        x0 = 100
        q = ease_out_cubic(t / 0.35)
        img.alpha_composite(scaled(big_s, 1, 0, q), (round(x0 - 60 * (1 - q)), ty0))
        y = ty0 + big_s.height + 10
        for k, s in enumerate(line_s):
            t0 = 0.35 + 0.25 * k
            if t >= t0:
                q = ease_out_cubic((t - t0) / 0.3)
                img.alpha_composite(scaled(s, 1, 0, q), (round(x0 - 60 * (1 - q)), y))
            y += s.height + 6
        if cells:
            if thanks is not None and t >= 0.5:
                img.alpha_composite(scaled(thanks, 1, 0, ease_out_cubic((t - 0.5) / 0.3)),
                                    (round(gx0 + 12), round(gy0 - thanks.height - 10)))
            for j, c in enumerate(cells):
                t0 = 0.7 + 0.08 * j
                if t >= t0:
                    k = ease_out_back((t - t0) / 0.3)
                    cx = gx0 + (j % cols) * cw + cw / 2
                    cy = gy0 + (j // cols) * ch + c.height / 2
                    paste_center(img, scaled(c, k), cx, cy)
        flash(img, i)
        rgb = img.convert("RGB")
        cache["img"] = rgb
        return rgb

    return encode(frame, n, out)


# ---------- panneaux autour du Short ----------

def _dots(draw, cx: float, y: float, idx: int, n: int, color) -> None:
    """Compte à rebours : un point par moment ; déjà vus en blanc, en cours en couleur, à venir en creux."""
    n_show = min(n, 20)
    gap = min(30, (SIDE - 120) / max(1, n_show - 1)) if n_show > 1 else 0
    x = cx - gap * (n_show - 1) / 2
    cur = round(idx * (n_show - 1) / max(1, n - 1)) if n > n_show else idx
    for k in range(n_show):
        if k == cur:
            r = 13
            draw.ellipse((x - r, y - r, x + r, y + r), fill=tuple(color) + (255,), outline=(0, 0, 0, 255), width=3)
        elif k < cur:
            r = 8
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 255, 255, 235))
        else:
            r = 8
            draw.ellipse((x - r, y - r, x + r, y + r), outline=GREY + (255,), width=3)
        x += gap


def panel(out: Path, header: str, label: str, title: str, name: str, avatar, color, idx: int, n: int,
          tease: str = "", platform: str = "") -> Path:
    """Habillage 1920x1080 transparent posé sur le moment : à gauche l'en-tête, le rang, le streamer et le compte
    à rebours ; à droite le titre du moment (mots clés en jaune) et, parfois, une phrase qui donne envie de rester."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    col_cx = SIDE / 2
    if header:
        hs = text_sprite(header.upper(), 34, YELLOW, stroke=3, shadow=8)
        if hs.width > SIDE - 40:
            hs = scaled(hs, (SIDE - 40) / hs.width)
        paste_center(img, hs, col_cx, 90)
    y_label = 390
    if label:
        ls = text_sprite(label, 230 if len(label) <= 3 else 170, color, stroke=12, shadow=20)
        if ls.width > SIDE - 40:
            ls = scaled(ls, (SIDE - 40) / ls.width)
        paste_center(img, ls, col_cx, y_label)
    who = name_tag(name, avatar, color, size=110, font_size=42)
    if who is not None:
        if who.width > SIDE - 40:
            who = scaled(who, (SIDE - 40) / who.width)
        y_who = y_label + 230 if label else y_label
        paste_center(img, who, col_cx, y_who)
        where = {"twitch": ("SUR TWITCH", style.PURPLE), "youtube": ("SUR YOUTUBE", (230, 33, 23))}.get(platform)
        if where:
            pill = text_sprite(where[0], 26, WHITE, stroke=0, shadow=0, weight="black")
            pw, ph = pill.width + 10, pill.height
            px, py = col_cx - pw / 2, y_who + 70
            d.rounded_rectangle((px, py, px + pw, py + ph), radius=ph // 2, fill=where[1] + (255,))
            img.alpha_composite(pill, (round(px + 5), round(py)))
    if n > 1:
        _dots(d, col_cx, H - 110, idx, n, color)
    # colonne de droite
    x0 = SIDE + FG_W + 56
    max_w = W - x0 - 56
    words = style.key_words(title)
    if words:
        size = 66
        while True:
            fnt = style.font(size, "black")
            lines = style.wrap(words, fnt, max_w, max_lines=7)
            if len(lines) <= 6 or size <= 40:
                break
            size -= 4
        lines = lines[:6]
        step = round(size * 1.16)
        block = step * len(lines) + (90 if tease else 0)
        y = H / 2 - block / 2 - 20
        space = d.textlength(" ", font=fnt)
        for line in lines:
            x = x0
            for w, hot in line:
                style._shadow_text(img, (x, y), w, fnt, YELLOW if hot else WHITE, shadow=10, offset=(0, 5), stroke=4)
                x += d.textlength(w, font=fnt) + space
            y += step
        if tease:
            tf = style.font(34, "black")
            tw = d.textlength(tease.upper(), font=tf)
            d.rounded_rectangle((x0 - 4, y + 24, x0 + tw + 32, y + 24 + 58), radius=14, fill=tuple(color) + (255,))
            d.text((x0 + 14, y + 33), tease.upper(), font=tf, fill=(14, 14, 14, 255))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


# ---------- miniature ----------

def thumbnail(game, cam, big: str, hook: str, tag: str, out: Path) -> Path | None:
    """Miniature 1280x720 : image du n° 1, étiquette, « TOP 15 » en très gros (chiffre dans un bloc jaune),
    accroche du n° 1 en 2 lignes, facecam encadrée et penchée à droite."""
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

    if game is None:
        return None
    TW, TH = 1280, 720
    bg = ImageOps.fit(game.convert("RGB"), (TW, TH), Image.LANCZOS)
    bg = ImageEnhance.Contrast(ImageEnhance.Color(bg).enhance(1.3)).enhance(1.1).convert("RGBA")
    shade = Image.new("L", (TW, 1))
    for x in range(TW):  # gauche assombrie pour le texte
        shade.putpixel((x, 0), round(255 * min(0.82, max(0.0, 1 - x / 860) * 0.9)))
    bg.alpha_composite(Image.merge("RGBA", (*(Image.new("L", (TW, TH), 0),) * 3, shade.resize((TW, TH)))))
    d = ImageDraw.Draw(bg)
    x0, y = 50, 46
    if tag:
        tf = style.font(48, "black")
        style._shadow_text(bg, (x0, y), tag.upper(), tf, YELLOW, shadow=8, offset=(0, 4), stroke=3)
        y += 70
    # « TOP » blanc + nombre dans un bloc jaune
    m = re.match(r"^(\D*?)\s*(\d+)\s*(.*)$", big.strip())
    head, num, rest = (m.group(1), m.group(2), m.group(3)) if m else (big, "", "")
    bf = style.font(170, "black")
    x = x0
    if head:
        style._shadow_text(bg, (x, y), head.upper(), bf, WHITE, shadow=14, offset=(0, 7), stroke=5)
        x += d.textlength(head.upper() + " ", font=bf)
    if num:
        nw = d.textlength(num, font=bf)
        d.rounded_rectangle((x - 10, y + 18, x + nw + 26, y + 200), radius=26, fill=YELLOW + (255,))
        d.text((x + 8, y + 2), num, font=bf, fill=(14, 14, 14))
        x += nw + 50
    if rest:
        style._shadow_text(bg, (x, y + 60), rest.upper(), style.font(80, "black"), WHITE, stroke=4)
    y += 225
    words = style.key_words(hook)
    if words:
        max_w = 700 if cam is not None else 1150
        size = 74
        while True:
            fnt = style.font(size, "black")
            lines = style.wrap(words, fnt, max_w, max_lines=9)
            if len(lines) <= 2 or size <= 48:
                break
            size -= 6
        for line in lines[:2]:
            xx = x0
            for w, hot in line:
                style._shadow_text(bg, (xx, y), w, fnt, YELLOW if hot else WHITE, shadow=12, offset=(0, 6), stroke=4)
                xx += d.textlength(w + " ", font=fnt)
            y += round(size * 1.1)
    if cam is not None:
        cw = 440
        ch = min(max(10, round(cw * cam.height / max(1, cam.width))), 400)
        face = ImageOps.fit(cam.convert("RGB"), (cw, ch), Image.LANCZOS)
        b = 10
        frame = Image.new("RGBA", (cw + 2 * b, ch + 2 * b), (0, 0, 0, 0))
        ImageDraw.Draw(frame).rounded_rectangle((0, 0, frame.width - 1, frame.height - 1), radius=34,
                                                fill=YELLOW + (255,))
        mask = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, cw - 1, ch - 1), radius=26, fill=255)
        frame.paste(face, (b, b), mask)
        frame = frame.rotate(4, resample=Image.BICUBIC, expand=True)
        shadow = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        shadow.putalpha(frame.getchannel("A").point(lambda a: 170 if a else 0))
        shadow = shadow.filter(ImageFilter.GaussianBlur(16))
        px, py = TW - frame.width - 36, TH - frame.height - 40
        bg.alpha_composite(shadow, (px, py + 14))
        bg.alpha_composite(frame, (px, py))
    out.parent.mkdir(parents=True, exist_ok=True)
    bg.convert("RGB").save(out, "JPEG", quality=90, optimize=True)
    if out.stat().st_size > 1_900_000:  # limite YouTube : 2 Mo
        bg.convert("RGB").save(out, "JPEG", quality=74, optimize=True)
    return out


# ---------- habillage plein écran (version 16:9 du moment) ----------

def corner(out: Path, label: str, color, idx: int, n: int, text: str = "", right: bool = False) -> Path:
    """Petit repère permanent dans un coin (là où la facecam n'est pas) : rang dans un bloc de couleur, « TOP 15 ·
    GTA 6 » à côté, et les points du compte à rebours dessous."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad, x0, y0 = 22, 40, 36
    lf = style.font(64, "black")
    tf = style.font(30, "black")
    lw = d.textlength(label, font=lf) if label else 0
    tw = d.textlength(text.upper(), font=tf) if text else 0
    bw = (lw + 2 * pad if label else 0)
    box_h = 92
    total = bw + (tw + 2 * pad if text else 0)
    if right:
        x0 = W - 40 - total
    if text:
        d.rounded_rectangle((x0 + bw - (16 if label else 0), y0, x0 + total, y0 + box_h), radius=18,
                            fill=(12, 12, 16, 200))
        d.text((x0 + bw + pad, y0 + box_h / 2), text.upper(), font=tf, fill=WHITE + (255,), anchor="lm")
    if label:
        d.rounded_rectangle((x0, y0, x0 + bw, y0 + box_h), radius=18, fill=tuple(color) + (255,))
        d.text((x0 + bw / 2, y0 + box_h / 2 + 2), label, font=lf, fill=(14, 14, 14, 255), anchor="mm")
    if n > 1:
        n_show = min(n, 20)
        gap = 22
        cx = x0 + (n_show - 1) * gap / 2 + 10 if not right else x0 + total - (n_show - 1) * gap / 2 - 10
        y = y0 + box_h + 26
        x = cx - gap * (n_show - 1) / 2
        cur = round(idx * (n_show - 1) / max(1, n - 1)) if n > n_show else idx
        for k in range(n_show):
            r = 9 if k == cur else 6
            if k == cur:
                d.ellipse((x - r, y - r, x + r, y + r), fill=tuple(color) + (255,), outline=(0, 0, 0, 255), width=2)
            elif k < cur:
                d.ellipse((x - r, y - r, x + r, y + r), fill=(255, 255, 255, 235), outline=(0, 0, 0, 160), width=1)
            else:
                d.ellipse((x - r, y - r, x + r, y + r), outline=(255, 255, 255, 200), width=2)
            x += gap
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def lower_third(out: Path, label: str, title: str, name: str, avatar, color, platform: str = "",
                right: bool = False) -> Path:
    """Bandeau d'annonce du moment (affiché ~5 s au début, il glisse) : gros rang dans un bloc de couleur, titre du
    moment sur fond sombre (mots clés en jaune), photo et pseudo du streamer au-dessus. Au-dessus des sous-titres,
    du côté opposé à la facecam."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    words = style.key_words(title)
    max_w = 860
    size = 50
    while True:
        fnt = style.font(size, "black")
        lines = style.wrap(words, fnt, max_w, max_lines=9) if words else []
        if len(lines) <= 2 or size <= 34:
            break
        size -= 4
    lines = lines[:2]
    step = round(size * 1.2)
    text_w = max((sum(d.textlength(w, font=fnt) for w, _ in ln) + d.textlength(" ", font=fnt) * (len(ln) - 1)
                  for ln in lines), default=0)
    pad = 28
    bar_h = max(step * len(lines) + 2 * pad - 8, 120)
    lf = style.font(110 if len(label) <= 3 else 80, "black")
    sq = max(bar_h, round(d.textlength(label, font=lf)) + 40) if label else 0
    bar_w = text_w + 2 * pad
    total = sq + bar_w
    bottom = H - 150
    top = bottom - bar_h
    x0 = W - 60 - total if right else 60
    # bloc du rang + bande du titre
    if label:
        d.rounded_rectangle((x0, top, x0 + sq, bottom), radius=22, fill=tuple(color) + (255,))
        d.text((x0 + sq / 2, top + bar_h / 2 + 4), label, font=lf, fill=(14, 14, 14, 255), anchor="mm")
    bx = x0 + sq - (22 if label else 0)
    d.rounded_rectangle((bx, top, x0 + total, bottom), radius=22, fill=(12, 12, 16, 215))
    if label:
        d.rectangle((x0 + sq - 22, top, x0 + sq, bottom), fill=tuple(color) + (255,))
    y = top + (bar_h - step * len(lines)) / 2
    space = d.textlength(" ", font=fnt)
    for ln in lines:
        x = x0 + sq + pad
        for w, hot in ln:
            d.text((x, y), w, font=fnt, fill=(YELLOW if hot else WHITE) + (255,))
            x += d.textlength(w, font=fnt) + space
        y += step
    who = name_tag(name, avatar, color, size=86, font_size=40)
    if who is not None:
        wx = x0 + total - who.width if right else x0
        img.alpha_composite(who, (round(wx), round(top - who.height - 12)))
        where = {"twitch": ("SUR TWITCH", style.PURPLE), "youtube": ("SUR YOUTUBE", (230, 33, 23))}.get(platform)
        if where:
            pill = text_sprite(where[0], 24, WHITE, stroke=0, shadow=0)
            pw, ph = pill.width + 8, pill.height
            px = wx + who.width + 16 if not right else wx - pw - 16
            py = top - who.height / 2 - 12 - ph / 2
            d.rounded_rectangle((px, py, px + pw, py + ph), radius=ph // 2, fill=where[1] + (255,))
            img.alpha_composite(pill, (round(px + 4), round(py)))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out
