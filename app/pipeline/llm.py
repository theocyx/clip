"""IA 100 % locale (Ollama) : note les moments candidats et écrit un titre accrocheur.

Sans Ollama disponible, le classement repose uniquement sur l'analyse audio/texte.
"""
from __future__ import annotations

import json
import logging
import re
import time

import httpx

from .. import gpu
from ..config import get_settings

log = logging.getLogger(__name__)

PROMPT = """Tu es un monteur expert en clips TikTok / YouTube Shorts francophones.
Voici la transcription d'un extrait d'un live (sujet du live : « {video_title} »){who} :

\"\"\"{text}\"\"\"

Évalue son potentiel viral (drôle, surprenant, émouvant, instructif, autonome et compréhensible sans contexte).
Note de 1 à 10 AVEC UNE DÉCIMALE, à choisir pour CET extrait (il n'y a aucune note par défaut) : 1 à 2 sans
intérêt, 3 à 4 bavardage ou moment plat, 5 à 6 correct mais oubliable, 7 bon, 8 très bon (on a envie de le
partager), 9 à 10 exceptionnel. La décimale dit où il se place dans sa tranche (bas, milieu ou haut) : deux
extraits n'ont presque jamais la même note. Sois exigeant : la plupart des extraits valent 3 à 6. 7 et plus seulement si un inconnu qui ne connaît pas
le streamer regarderait jusqu'au bout et le partagerait. Bavardage, lecture du chat, attente, menu, chargement :
3 au maximum. Notre chaîne parle de GTA : un extrait qui ne parle pas du jeu (ou du RP) vaut 4 au maximum.
Si l'extrait est une publicité, un passage sponsorisé, un placement de produit, un partenariat, un code promo,
un appel à s'abonner ou à cliquer sur un lien : mets "pub": true et "score": 1.
Règles pour être vu au maximum sur TikTok et YouTube Shorts (style des clips GTA 6 qui font le plus de vues) :
- Titre : 30 à 60 caractères, comme un pote qui raconte la scène à l'oral : {name_rule} + ce qu'il fait ou sa
  réaction dans CET extrait + « GTA 6 » (ou le jeu / serveur RP). Pas tout en majuscules, sans guillemets,
  jamais vulgaire ni trompeur (rien qui n'est pas dans l'extrait). NE RECOPIE PAS le sujet du live (pas de « live », « stream », nombre d'heures ni de hashtag) : chaque clip
  doit avoir un titre unique.{recent}
- Accroche (affichée en gros sur la vidéo pendant tout le clip) : 7 à 10 mots qui décrivent CETTE situation au
  présent, ton oral et drôle, avec {name_hook} et « GTA 6 » si ça colle. Jamais un résumé plat, une promesse
  fausse, ni une lettre à la place d'un nom.
- Question : une question courte (8 mots max) sur CE moment, qui oblige à choisir son camp et à laquelle on
  répond en un mot dans les commentaires (deux options, oui ou non, pronostic : « Il aurait dû fuir ou se
  rendre ? », « Tu lui pardonnes ? »). Jamais un simple « ton avis ? ».
- Citation : la phrase la plus marquante (drôle, choquante, culte) dite dans l'extrait, recopiée MOT POUR MOT
  depuis la transcription, 3 à 9 mots, sans guillemets. Rien d'inventé ni de vulgaire.
Réponds UNIQUEMENT en JSON : {{"pub": <true|false>, "score": <note de 1 à 10 avec une décimale>, "title": "<titre en français, 60 caractères max, sans hashtag>", "hook": "<accroche affichée sur la vidéo, 7 à 10 mots, terminée par 1 emoji en lien avec le contenu (ex. 😭 💀 😂 🤯 😱), sans hashtag>", "question": "<question courte pour les commentaires>", "quote": "<citation mot pour mot>"}}"""


def _ollama_ok() -> bool:
    s = get_settings()
    if not s.ollama_url:
        return False
    try:
        r = httpx.get(f"{s.ollama_url}/api/tags", timeout=5)
        names = [m.get("name", "") for m in r.json().get("models", [])]
        want = s.ollama_model if ":" in s.ollama_model else s.ollama_model + ":latest"
        if want not in names:
            log.info("Téléchargement du modèle %s dans Ollama…", s.ollama_model)
            httpx.post(f"{s.ollama_url}/api/pull", json={"model": s.ollama_model, "stream": False}, timeout=3600)
        return True
    except Exception as e:
        log.warning("Ollama indisponible (%s).", e)
        return False


def provider() -> str:
    """Fournisseur actif : ollama ou none (la tour gaming allumée compte comme une IA disponible)."""
    if get_settings().gpu_llm and gpu.can("llm"):
        return "ollama"
    return "ollama" if _ollama_ok() else "none"


def available() -> bool:
    return provider() != "none"


def note10(value) -> float:
    """Note sur 10 à une décimale : « 7,4 », « 7.4/10 » ou 74 (sur 100) donnent 7.4 (ValueError si illisible)."""
    x = float(str(value).replace(",", ".").split("/")[0].strip())
    if 10 < x <= 100:
        x /= 10
    return round(max(0.0, min(10.0, x)), 1)


def parse(content: str) -> tuple[float, str, str, str, str] | None:
    """(score, titre, accroche, question, citation). Score 0 si l'IA y voit une pub / un passage sponsorisé."""
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return None
    data = json.loads(m.group(0))
    clean = lambda k, n: str(data.get(k, "")).strip().strip('"')[:n]  # noqa: E731
    pub = data.get("pub") in (True, "true", "oui", 1)
    return (0.0 if pub else note10(data.get("score", 0)), clean("title", 90), clean("hook", 60), clean("question", 90),
            clean("quote", 80))


_rate_checked: dict[str, tuple[float, bool]] = {}


def rate_model() -> str:
    """Modèle du serveur pour noter / relire (OLLAMA_RATE_MODEL) s'il est déjà téléchargé, sinon "" (OLLAMA_MODEL).
    Jamais de téléchargement ici : 5 Go au milieu d'une analyse bloqueraient le traitement des lives."""
    s = get_settings()
    name = s.ollama_rate_model
    if not name or name == s.ollama_model or not s.ollama_url:
        return ""
    at, ok = _rate_checked.get(name, (0.0, False))
    if name not in _rate_checked or time.monotonic() - at > 600:
        try:
            r = httpx.get(f"{s.ollama_url}/api/tags", timeout=5)
            ok = any(m.get("name", "") in (name, name + ":latest") for m in r.json().get("models", []))
        except Exception:
            ok = False
        if not ok:
            log.warning("Modèle %s absent d'Ollama : notes faites par %s (ollama pull %s pour mieux noter)",
                        name, s.ollama_model, name)
        _rate_checked[name] = (time.monotonic(), ok)
    return name if ok else ""


def ensure_model(name: str) -> bool:
    """Télécharge un modèle Ollama s'il manque (ex. le modèle plus fort réservé aux scripts d'actu)."""
    s = get_settings()
    try:
        r = httpx.get(f"{s.ollama_url}/api/tags", timeout=5)
        if any(m.get("name", "") in (name, name + ":latest") for m in r.json().get("models", [])):
            return True
        log.info("Téléchargement du modèle %s dans Ollama (une seule fois)…", name)
        httpx.post(f"{s.ollama_url}/api/pull", json={"model": name, "stream": False}, timeout=3600).raise_for_status()
        return True
    except Exception as e:
        log.warning("Modèle %s indisponible (%s)", name, e)
        return False


def _ask_ollama(prompt: str, timeout: float = 600, max_tokens: int | None = None, num_ctx: int = 4096,
                model: str = "", json_mode: bool = True, temperature: float = 0.5) -> str:
    s = get_settings()
    options = {"temperature": temperature, "num_ctx": num_ctx}
    if max_tokens:
        options["num_predict"] = max_tokens
    if s.gpu_llm and gpu.can("llm"):
        # tour gaming allumée : son modèle plus gros répond ; sinon (ou si elle lâche) l'IA du serveur
        out = gpu.ask(prompt, options, json_mode, timeout)
        if out is not None:
            return out
    if not s.ollama_url:
        raise RuntimeError("IA indisponible (tour gaming éteinte, pas d'Ollama sur le serveur)")
    # think: false : Qwen 3.5 « réfléchit » par défaut (lent, et casse parfois le JSON)
    body = {"model": model or s.ollama_model, "stream": False, "prompt": prompt, "options": options, "think": False}
    if json_mode:
        body["format"] = "json"
    if model and model != s.ollama_model:
        body["keep_alive"] = "2m"  # gros modèle : libère vite la mémoire pour le reste
    r = httpx.post(f"{s.ollama_url}/api/generate", json=body, timeout=timeout)
    if r.status_code == 400 and "think" in r.text:
        body.pop("think")  # ancien modèle qui refuse l'option : on redemande sans
        r = httpx.post(f"{s.ollama_url}/api/generate", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()["response"]


def rate(text: str, video_title: str, which: str | None = None, guidance: str = "",
         recent: list[str] | None = None, streamer: str = "", hint: str = "") -> tuple[float, str, str, str, str] | None:
    """guidance : leçons tirées des clips déjà publiés (voir app/learning.py), ajoutées au prompt.

    recent : titres déjà utilisés, que l'IA ne doit pas reprendre. streamer : nom à citer dans le titre.
    hint : ce que les signaux objectifs ont vu (rafale du chat, cris), donné à l'IA comme indice."""
    which = which or provider()
    avoid = ""
    if recent:
        avoid = "\n  Titres déjà utilisés (interdit de les reprendre ou de les imiter) :\n" + "\n".join(
            f"  - {t}" for t in recent[:12])
    who = f", streamer : {streamer}" if streamer else ""
    name_rule = f"le nom du streamer ({streamer})" if streamer else "ce que fait le joueur (nom inconnu : pas de nom)"
    name_hook = f"le nom {streamer}" if streamer else "« il » (nom du streamer inconnu)"
    prompt = PROMPT.format(video_title=video_title, text=text[:4000], recent=avoid, who=who,
                           name_rule=name_rule, name_hook=name_hook)
    if hint:
        prompt = prompt.replace("\n\nÉvalue son potentiel viral", f"\n\nIndice : {hint}\n\nÉvalue son potentiel viral", 1)
    if guidance:
        prompt = guidance.strip() + "\n\n" + prompt
    try:
        if which == "ollama":
            return parse(_ask_ollama(prompt, model=rate_model()))
    except Exception as e:
        log.warning("Notation IA échouée (%s) : %s", which, e)
    return None


ANALYZE = """Tu es un expert des clips TikTok / YouTube Shorts francophones sur GTA.
Notre objectif : {goal} vues par Short. Nos meilleurs en sont encore loin : il faut faire beaucoup mieux.
Voici les Shorts de notre chaîne qui ont LE PLUS de vues (titre, accroche, vues, début de la transcription) :
{top}

Et ceux qui ont floppé :
{flop}
{facts}
Compare-les. Qu'est-ce qui fait la différence (streamer, type de moment, humour, tension, accroche, titre) ?
N'invente aucun chiffre (durée, vues, heure) qui n'est pas écrit ci-dessus. Chaque règle doit dire quoi faire.
Réponds UNIQUEMENT en JSON : {{"rules": ["<règle courte et concrète>", "..."]}} avec 3 à 5 règles en français."""


def analyze(top: list[dict], flop: list[dict], facts: list[str] | None = None) -> list[str]:
    """Demande à l'IA locale ce qui distingue les clips qui marchent. Liste vide si indisponible.
    facts : faits mesurés (vues par streamer, durée…) qu'elle ne doit pas contredire."""
    if provider() != "ollama":
        return []
    views = lambda c: f" ({c['views']} vues)" if c.get("views") is not None else ""  # noqa: E731
    fmt = lambda items: "\n".join(  # noqa: E731
        f"- « {c.get('title', '')} »{views(c)} / accroche « {c.get('hook', '')} » : {c.get('text', '')[:300]}"
        for c in items)
    extra = ("\nFaits mesurés sur tous nos Shorts (vrais, à respecter) :\n" + "\n".join(f"- {f}" for f in facts)
             + "\n") if facts else ""
    try:
        content = _ask_ollama(ANALYZE.format(top=fmt(top), flop=fmt(flop), facts=extra,
                                             goal=get_settings().view_goal))
        m = re.search(r"\{.*\}", content or "", re.S)
        rules = json.loads(m.group(0)).get("rules", []) if m else []
        return [str(r).strip()[:200] for r in rules if str(r).strip()][:5]
    except Exception as e:
        log.warning("Analyse IA des performances échouée : %s", e)
        return []


POLISH = """Tu es le rédacteur en chef d'une chaîne YouTube Shorts / TikTok francophone sur GTA.
On ne publie que les meilleurs extraits : sois très exigeant. Voici un extrait prêt à partir.

Transcription : \"\"\"{text}\"\"\"
Titre actuel : « {title} »
Accroche affichée en haut de la vidéo : « {hook} »

1. Note de 1 à 10, avec une décimale choisie pour CET extrait (aucune note par défaut), sa chance de faire beaucoup de vues auprès d'inconnus
   (7+ seulement si on le regarde jusqu'au bout et qu'on a envie de le partager ou de commenter).
2. Améliore le titre : 30 à 60 caractères, ce qui se passe vraiment, à l'oral comme un pote qui raconte
   (le streamer + ce qu'il fait ou sa réaction + « GTA 6 »), curiosité sans dévoiler la fin, sans hashtag, sans « live » ni « stream », sans guillemets, jamais vulgaire
   ni trompeur (ne promets rien qui n'est pas dans l'extrait). Garde le titre actuel s'il est déjà excellent.{recent}
3. Une question courte (8 mots max) sur CE moment, qui oblige à choisir son camp et se répond en un mot
   dans les commentaires (deux options, oui ou non, ou un pronostic). Jamais un simple « ton avis ? ».
Réponds UNIQUEMENT en JSON : {{"score": <note de 1 à 10 avec une décimale>, "title": "<titre>", "question": "<question>"}}"""


def polish(text: str, title: str, hook: str = "", guidance: str = "",
           recent: list[str] | None = None) -> tuple[float, str, str] | None:
    """Deuxième lecture avant l'envoi, avec les leçons tirées des stats : (note, titre, question) ou None."""
    if not text.strip() or provider() != "ollama":
        return None
    avoid = ""
    if recent:
        avoid = "\n   Titres déjà publiés (interdit de les reprendre) :\n" + "\n".join(f"   - {t}" for t in recent[:12])
    prompt = POLISH.format(text=text[:4000], title=title, hook=hook, recent=avoid)
    if guidance:
        prompt = guidance.strip() + "\n\n" + prompt
    try:
        m = re.search(r"\{.*\}", _ask_ollama(prompt, model=rate_model()) or "", re.S)
        if not m:
            return None
        data = json.loads(m.group(0))
        return (note10(data.get("score", 0)), str(data.get("title", "")).strip().strip('"')[:90],
                str(data.get("question", "")).strip().strip('"')[:90])
    except Exception as e:
        log.warning("Relecture IA échouée : %s", e)
        return None


CAPTION = """Voici ce que dit un streamer pendant un moment de son live GTA 6 (transcription automatique, avec des
erreurs possibles) :
« {text} »
Titre actuel du clip : « {title} »
Écris une légende courte (4 à 8 mots) qui dit clairement CE QUI SE PASSE dans la scène, au présent, en français
correct, comme dans un TOP YouTube : sujet + action (exemples : « Il vole un avion en plein braquage », « La police
le rattrape en pleine fuite », « Son chien attaque un passant »). Pas de citation, pas de guillemets, pas d'emoji,
pas de hashtag, pas le nom du jeu, pas le nom du streamer, rien d'inventé. Si le titre actuel dit déjà clairement
ce qui se passe, garde-le en plus court.
Réponds UNIQUEMENT en JSON : {{"caption": "<légende>"}}"""


def caption(text: str, title: str, timeout: float = 180) -> str:
    """Légende courte « sujet + action » d'un moment (vidéo de la semaine), "" si l'IA locale n'est pas là ou
    répond mal (le titre du Short servira)."""
    if provider() != "ollama" or not (text or title).strip():
        return ""
    try:
        m = re.search(r"\{.*\}", _ask_ollama(CAPTION.format(text=(text or "")[:2500], title=title), timeout=timeout,
                                               max_tokens=60, temperature=0.4) or "", re.S)
        out = str(json.loads(m.group(0)).get("caption", "")).strip().strip('"«» .') if m else ""
    except Exception as e:
        log.warning("Légende IA impossible : %s", e)
        return ""
    words = out.split()
    if not 3 <= len(words) <= 10 or re.search(r"[#@\"“”]|https?://", out):
        return ""
    return out[:1].upper() + out[1:]
