"""IA : note les moments candidats et écrit un titre accrocheur.

Ordre : IA en ligne gratuites (app/pipeline/cloud.py, si une clé est dans le .env), puis la tour gaming, puis
Ollama sur le serveur. Sans aucune IA, le classement repose uniquement sur l'analyse audio/texte.
"""
from __future__ import annotations

import heapq
import itertools
import json
import logging
import re
import threading
import time
from contextlib import contextmanager

import httpx

from .. import gpu
from . import calibrate, cloud, sponsor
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
{criteria}{cut}
Réponds UNIQUEMENT en JSON : {{"pub": <true|false>,{cut_json} "criteres": {{"accroche": <0-10>, "autonome": <0-10>, "emotion": <0-10>, "chute": <0-10>}}, "score": <note de 1 à 10 avec une décimale>, "title": "<titre en français, 60 caractères max, sans hashtag>", "hook": "<accroche affichée sur la vidéo, 7 à 10 mots, terminée par 1 emoji en lien avec le contenu (ex. 😭 💀 😂 🤯 😱), sans hashtag>", "question": "<question courte pour les commentaires>", "quote": "<citation mot pour mot>"}}"""


CRITERIA = """Avant la note globale, note 4 critères de 0 à 10 (une décimale), chacun indépendamment :
- accroche : les 3 premières secondes donnent-elles envie de rester (cri, action, phrase choc) ?
- autonome : un inconnu comprend-il ce qui se passe sans avoir vu le reste du live ?
- emotion : à quel point c'est drôle, tendu, surprenant ou impressionnant ?
- chute : y a-t-il une fin marquante (punchline, retournement, réaction) plutôt qu'une coupure en plein milieu ?
La note globale doit rester cohérente avec ces 4 critères."""

# poids des critères dans la note : l'émotion et l'accroche font les vues (stats du 05/12 : titres « citation »,
# moments forts du chat), un clip incompréhensible ou sans chute est zappé
WEIGHTS = {"accroche": 0.3, "autonome": 0.2, "emotion": 0.35, "chute": 0.15}
RATE_TOKENS = 400  # réponse bornée : un petit modèle en JSON part parfois en blancs sans fin (délai dépassé)
POLISH_TOKENS = 300


CUT = """
La transcription est en phrases numérotées [n] (avec le temps depuis le début de l'extrait). Le passage repéré
automatiquement va de la phrase {a} à la phrase {b} ; les autres phrases sont ce qui est dit juste avant et juste
après. Choisis le meilleur découpage pour un Short de {lo} à {hi} secondes :
- debut : la phrase où le clip commence. On doit comprendre la situation tout de suite : pas de long bavardage
  avant l'action, mais garde la mise en place si la suite n'a aucun sens sans elle.
- fin : la phrase où il finit, juste après la chute (punchline, réaction, résultat), jamais en plein milieu.
Ta note, ton titre, ton accroche et ta citation portent sur le clip tel que tu le découpes."""


def parse_cut(content: str) -> tuple[int, int] | None:
    """(debut, fin) choisis par l'IA (numéros de phrases à partir de 1), None si absents ou incohérents."""
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
        a, b = int(float(data["debut"])), int(float(data["fin"]))
    except (KeyError, TypeError, ValueError):
        return None
    return (a, b) if 1 <= a <= b else None


def blend(score: float, crit: dict | None) -> float:
    """Note finale : note globale mélangée à la moyenne pondérée des critères (LLM_RUBRIC_MIX).
    Une note globale plafonnée par les règles (≤ 4 : bavardage, hors GTA, pub) reste telle quelle."""
    mix = max(0.0, min(1.0, get_settings().llm_rubric_mix))
    if not mix or not isinstance(crit, dict) or score <= 4:
        return score
    vals = {}
    for k in WEIGHTS:
        try:
            vals[k] = note10(crit[k])
        except (KeyError, TypeError, ValueError):
            pass
    if len(vals) < 3:  # critères absents ou illisibles : note globale seule
        return score
    rubric = sum(WEIGHTS[k] * v for k, v in vals.items()) / sum(WEIGHTS[k] for k in vals)
    return round((1 - mix) * score + mix * rubric, 1)


class _Gate:
    """Une seule question à la fois à l'IA du serveur (CPU) : sinon elles s'empilent dans Ollama et le délai de
    chacune compte l'attente des autres (14/12 : 24 notations échouées en 8 h). Les notes et relectures des clips
    (priorité 0) passent avant le reste (scripts d'actu, légendes, réponses aux commentaires)."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._busy = False
        self._waiting: list[tuple[int, int]] = []
        self._seq = itertools.count()

    @contextmanager
    def hold(self, priority: int):
        ticket = (priority, next(self._seq))
        with self._cv:
            heapq.heappush(self._waiting, ticket)
            while self._busy or self._waiting[0] != ticket:
                self._cv.wait()
            heapq.heappop(self._waiting)
            self._busy = True
        try:
            yield
        finally:
            with self._cv:
                self._busy = False
                self._cv.notify_all()


GATE = _Gate()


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


def api_ready(judge: str | None = None) -> bool:
    """Une IA en ligne gratuite (app/pipeline/cloud.py) est configurée et pas en pause (et peut noter, si judge)."""
    return cloud.ready(judge)


def provider() -> str:
    """Fournisseur actif : ollama ou none (la tour gaming allumée et l'IA en ligne comptent comme une IA
    disponible ; le nom reste « ollama » pour l'appelant)."""
    if (get_settings().gpu_llm and gpu.can("llm")) or api_ready():
        return "ollama"
    return "ollama" if _ollama_ok() else "none"


def tower_llm() -> bool:
    """L'IA de la tour gaming (modèle 14B sur sa carte graphique) répond aux questions en ce moment."""
    return bool(get_settings().gpu_llm and gpu.can("llm"))


def fast_llm() -> bool:
    """Une IA rapide répond (tour gaming ou IA en ligne) : on peut lui soumettre plus de candidats."""
    return tower_llm() or api_ready()


def available() -> bool:
    return provider() != "none"


def note10(value) -> float:
    """Note sur 10 à une décimale : « 7,4 », « 7.4/10 » ou 74 (sur 100) donnent 7.4 (ValueError si illisible)."""
    x = float(str(value).replace(",", ".").split("/")[0].strip())
    if 10 < x <= 100:
        x /= 10
    return round(max(0.0, min(10.0, x)), 1)


def parse(content: str) -> tuple[float, str, str, str, str] | None:
    """(score, titre, accroche, question, citation). Score 0 si l'IA y voit une pub / un passage sponsorisé.
    Le score mélange la note globale et les critères (voir blend)."""
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return None
    data = json.loads(m.group(0))
    clean = lambda k, n: str(data.get(k, "")).strip().strip('"')[:n]  # noqa: E731
    pub = data.get("pub") in (True, "true", "oui", 1)
    return (0.0 if pub else blend(note10(data.get("score", 0)), data.get("criteres")), clean("title", 90), clean("hook", 60), clean("question", 90),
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


_TL = threading.local()


def last_judge() -> str:
    """« ia|modèle » qui a donné la dernière réponse de ce fil (sert au calibrage des notes)."""
    return getattr(_TL, "who", "")


@contextmanager
def forced(judge: str):
    """Pendant le calibrage : toutes les questions de ce fil vont à cette IA seule (nom d'un fournisseur en ligne,
    ou "local" pour l'IA du serveur), sans repli."""
    prev = getattr(_TL, "force", None)
    _TL.force = judge
    try:
        yield
    finally:
        _TL.force = prev


def _ask_ollama(prompt: str, timeout: float = 600, max_tokens: int | None = None, num_ctx: int = 4096,
                model: str = "", json_mode: bool = True, temperature: float = 0.5, priority: int = 2,
                judge: str | None = None, skip: set[str] | frozenset[str] = frozenset(), local: bool = True) -> str:
    """priority : 0 = notes et relectures des clips (passent d'abord), 2 = le reste. Le délai ne compte que le
    temps de réponse de l'IA, pas l'attente de son tour. judge : "rate" / "polish" pour une question de notation
    (les IA en ligne écartées par le calibrage ne répondent pas). skip : IA en ligne à sauter pour cette question.
    local=False : jamais l'IA du serveur (trop faible pour cette question), RuntimeError si aucune autre ne répond."""
    s = get_settings()
    _TL.who = ""
    force = getattr(_TL, "force", None)
    options = {"temperature": temperature, "num_ctx": num_ctx}
    if max_tokens:
        options["num_predict"] = max_tokens
    if force and force != "local":
        out = cloud.ask(prompt, timeout=timeout, max_tokens=max_tokens, json_mode=json_mode, temperature=temperature,
                        only=force)
        if out is None:
            raise RuntimeError(f"IA en ligne {force} sans réponse")
        _TL.who = cloud.last_who()
        return out
    if force == "local":
        priority = 2  # calibrage de l'IA du serveur : la production passe avant
    elif cloud.configured():
        # IA en ligne gratuite d'abord (rapide, gros modèle) ; tous les fournisseurs en pause ou en échec : IA locale
        out = cloud.ask(prompt, timeout=timeout, max_tokens=max_tokens, json_mode=json_mode, temperature=temperature,
                        judge=judge, skip=skip)
        if out is not None:
            _TL.who = cloud.last_who()
            return out
    if not force and s.gpu_llm and gpu.can("llm"):
        # tour gaming allumée : son modèle plus gros répond ; sinon (ou si elle lâche) l'IA du serveur
        out = gpu.ask(prompt, options, json_mode, timeout)
        if out is not None:
            _TL.who = "tower|llm"
            return out
    if not local:
        raise RuntimeError("aucune IA assez forte ne répond en ce moment")
    if not s.ollama_url:
        raise RuntimeError("IA indisponible (tour gaming éteinte, pas d'Ollama sur le serveur)")
    # think: false : Qwen 3.5 « réfléchit » par défaut (lent, et casse parfois le JSON)
    body = {"model": model or s.ollama_model, "stream": False, "prompt": prompt, "options": options, "think": False}
    if json_mode:
        body["format"] = "json"
    if model and model != s.ollama_model and s.llm_keep_alive:
        # gros modèle gardé un moment : les notes arrivent par séries (le recharger à chaque fois coûtait cher)
        body["keep_alive"] = s.llm_keep_alive
    with GATE.hold(priority):
        r = httpx.post(f"{s.ollama_url}/api/generate", json=body, timeout=timeout)
        if r.status_code == 400 and "think" in r.text:
            body.pop("think")  # ancien modèle qui refuse l'option : on redemande sans
            r = httpx.post(f"{s.ollama_url}/api/generate", json=body, timeout=timeout)
    r.raise_for_status()
    _TL.who = f"ollama|{body['model']}"
    return r.json()["response"]


class BadAnswer(ValueError):
    """Réponse d'une IA qui n'a pas lu l'extrait : elle compte contre elle (voir cloud.distrust)."""


def _check_answer(data: dict, guidance: str) -> None:
    """Refuse la réponse d'une IA en ligne qui recopie la consigne au lieu de juger (22/12 : critères « 7 à 10 mots »
    et « punchline », titre d'un de nos anciens clips). L'IA du serveur garde ses replis (note globale seule)."""
    if not cloud.is_online(last_judge()):
        return
    crit = data.get("criteres")
    if isinstance(crit, dict) and crit:
        good = 0
        for v in crit.values():
            try:
                note10(v)
                good += 1
            except (TypeError, ValueError):
                pass
        if good < min(3, len(crit)):
            raise BadAnswer("critères sans note")
    title = str(data.get("title") or "").strip(" «»\"")
    if len(title.split()) >= 3 and f"« {title} »" in guidance:
        raise BadAnswer("titre d'un ancien clip recopié")


def _ask_judge(prompt: str, max_tokens: int, read, kind: str = "rate", calibrated: bool = True):
    """Question de notation : IA en ligne d'abord, puis gros modèle du serveur (OLLAMA_RATE_MODEL), puis le petit si le
    gros dépasse son délai, plante ou répond un JSON illisible. read(texte) → résultat, None si illisible (ou à
    refaire). Une réponse sans valeur d'une IA en ligne : la question passe à la suivante, pas deux fois à la même.
    Lève l'erreur si aucune ne répond."""
    s = get_settings()
    big = rate_model()
    tries = [big, ""] if big else [""]
    bad: set[str] = set()  # IA en ligne déjà essayées pour cette question
    err: Exception | None = None
    while tries:
        _TL.who = ""
        try:
            out = read(_ask_ollama(prompt, timeout=s.llm_rate_timeout, max_tokens=max_tokens, model=tries[0],
                                   priority=0, temperature=0.4, judge=kind, skip=bad))
            if out is not None and calibrated and out[0] > 0 and not cloud.credible(last_judge(), kind, out[0]):
                raise ValueError(f"note toujours {out[0]:g}")
            if out is not None:
                if calibrated and out[0] > 0:
                    # échelle propre à chaque IA ramenée sur la nôtre : 8 = aussi bon que nos meilleurs Shorts
                    note = calibrate.adjust(last_judge(), kind, out[0])
                    if note != out[0]:
                        log.debug("Note %s (%s) : %.1f brute → %.1f calibrée", last_judge(), kind, out[0], note)
                    out = (note, *out[1:])
                return out
            err = ValueError("réponse illisible")
        except Exception as e:  # noqa: BLE001
            err = e
            if isinstance(e, BadAnswer) and calibrated:
                cloud.distrust(last_judge(), str(e))
        online = last_judge().split("|")[0]
        if cloud.is_online(online) and online not in bad and not getattr(_TL, "force", None):
            bad.add(online)
            continue
        model = tries.pop(0)
        if tries:
            log.info("IA %s : %s, le petit modèle %s note à sa place", model, err, s.ollama_model)
    raise err or ValueError("pas de réponse")


def rate(text: str, video_title: str, which: str | None = None, guidance: str = "",
         recent: list[str] | None = None, streamer: str = "", hint: str = "",
         cut: dict | None = None, calibrated: bool = True) -> tuple | None:
    """guidance : leçons tirées des clips déjà publiés (voir app/learning.py), ajoutées au prompt.

    recent : titres déjà utilisés, que l'IA ne doit pas reprendre. streamer : nom à citer dans le titre.
    hint : ce que les signaux objectifs ont vu (rafale du chat, cris), donné à l'IA comme indice.
    cut : {"a", "b", "lo", "hi"} quand `text` est en phrases numérotées : l'IA choisit aussi le découpage, rendu en
    6e élément ((debut, fin) ou None).

    Une IA qui y voit une pub ne suffit pas : il faut un mot de pub dans le texte, ou l'accord d'une 2e IA (22/12 :
    une seule IA en ligne a fait jeter 285 bons moments, des scènes de chasse sans rien de publicitaire)."""
    which = which or provider()
    avoid = ""
    if recent:
        avoid = "\n  Titres déjà utilisés (interdit de les reprendre ou de les imiter) :\n" + "\n".join(
            f"  - {t}" for t in recent[:12])
    who = f", streamer : {streamer}" if streamer else ""
    name_rule = f"le nom du streamer ({streamer})" if streamer else "ce que fait le joueur (nom inconnu : pas de nom)"
    name_hook = f"le nom {streamer}" if streamer else "« il » (nom du streamer inconnu)"
    crit = CRITERIA if get_settings().llm_rubric_mix > 0 else ""
    prompt = PROMPT.format(video_title=video_title, text=text[:4000], recent=avoid, who=who,
                           name_rule=name_rule, name_hook=name_hook, criteria=crit,
                           cut=CUT.format(**cut) if cut else "",
                           cut_json=' "debut": <n° de phrase>, "fin": <n° de phrase>,' if cut else "")
    if hint:
        prompt = prompt.replace("\n\nÉvalue son potentiel viral", f"\n\nIndice : {hint}\n\nÉvalue son potentiel viral", 1)
    if guidance:
        prompt = guidance.strip() + "\n\n" + prompt
    pub_by: list[str] = []  # IA qui y ont vu une pub sans aucun mot de pub dans le texte

    def read(content: str):
        out = parse(content)
        if out is None:
            return None
        if out[0] > 0:
            _check_answer(_json(content), guidance)
        if calibrated and out[0] <= 0 and not sponsor.has_hint(text):
            pub_by.append(last_judge())
            if len(set(pub_by)) < 2:
                raise ValueError("y voit une pub sans aucun mot de pub, une autre IA tranche")
        return (*out, parse_cut(content)) if cut else out

    try:
        if which == "ollama":
            out = _ask_judge(prompt, RATE_TOKENS, read, "rate", calibrated)
            if calibrated and out[0] > 0:
                for who in pub_by:
                    cloud.distrust(who, "voit de la pub partout")
            return out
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
{criteria}
Réponds UNIQUEMENT en JSON : {{"criteres": {{"accroche": <0-10>, "autonome": <0-10>, "emotion": <0-10>, "chute": <0-10>}}, "score": <note de 1 à 10 avec une décimale>, "title": "<titre>", "question": "<question>"}}"""


def polish(text: str, title: str, hook: str = "", guidance: str = "",
           recent: list[str] | None = None, calibrated: bool = True) -> tuple[float, str, str] | None:
    """Deuxième lecture avant l'envoi, avec les leçons tirées des stats : (note, titre, question) ou None."""
    if not text.strip() or provider() != "ollama":
        return None
    avoid = ""
    if recent:
        avoid = "\n   Titres déjà publiés (interdit de les reprendre) :\n" + "\n".join(f"   - {t}" for t in recent[:12])
    crit = CRITERIA if get_settings().llm_rubric_mix > 0 else ""
    prompt = POLISH.format(text=text[:4000], title=title, hook=hook, recent=avoid, criteria=crit)
    if guidance:
        prompt = guidance.strip() + "\n\n" + prompt

    def read(content: str):
        m = re.search(r"\{.*\}", content or "", re.S)
        if not m:
            return None
        data = json.loads(m.group(0))
        _check_answer({**data, "title": "" if data.get("title") == title else data.get("title")}, guidance)
        return (blend(note10(data.get("score", 0)), data.get("criteres")),
                str(data.get("title", "")).strip().strip('"')[:90], str(data.get("question", "")).strip().strip('"')[:90])

    try:
        return _ask_judge(prompt, POLISH_TOKENS, read, "polish", calibrated)
    except Exception as e:
        log.warning("Relecture IA échouée : %s", e)
        return None


COMMENT = """Tu es la voix off d'une chaîne française de clips GTA 6. Tu racontes et commentes la scène pour quelqu'un
qui arrive sans contexte, comme un pote qui la regarde avec lui.
Streamer : {streamer}
Titre du clip : « {title} »
Ce qui est dit, phrase par phrase (transcription automatique, avec des erreurs possibles) :
{text}

Écris 3 phrases complètes à dire à l'oral, au présent, en français simple et correct. Tu parles du streamer à la 3e
personne (son nom, « il » ou « elle »), jamais « tu » :
- "intro" (8 à 16 mots) : le nom du streamer et la situation précise de ce passage, sans dévoiler la fin (le nom ne
  revient pas dans les deux autres phrases) ;
- "milieu" (6 à 14 mots) : une réaction ou une explication sur ce qui vient de se passer ; "apres" est le numéro de la
  phrase juste après laquelle tu la dis ;
- "fin" (8 à 16 mots) : un avis sur son choix ou sa réaction (bien joué ou non, et pourquoi).
Chaque phrase doit parler d'un détail précis de ce passage : elle ne doit pas pouvoir servir à un autre clip.
Le texte ne dit pas qui parle : les personnages du jeu et d'autres joueurs parlent aussi. N'attribue une phrase, un
choix ou un sentiment au streamer que si c'est évident.
Règles : jamais un mot sur le physique, l'origine, la santé ou la vie privée d'une personne ; aucun nom, lieu, chiffre
ou événement qui n'est pas dans le texte ; ne répète pas ses phrases ; ne recopie pas
cette consigne ; rien de vulgaire, pas d'emoji, de hashtag ni de guillemets. Tu n'as pas vu l'image : si le texte ne
permet pas de comprendre la scène, laisse "intro" vide.
Réponds UNIQUEMENT en JSON : {{"intro": "<phrase>", "milieu": "<phrase>", "apres": <n° de phrase>, "fin": "<phrase>"}}"""


COMMENT_CHECK = """Voici ce qui est dit dans un extrait de live GTA 6 (transcription automatique, avec des erreurs possibles).
Streamer : {streamer}
\"\"\"{text}\"\"\"

Une voix off a écrit ces phrases pour raconter et commenter l'extrait :
{lines}

Note chaque phrase de 0 à 10 :
- 0 à 3 : inventée, contredite par l'extrait, sans rapport avec lui ou incompréhensible ; ou qui attribue au streamer ce
  que dit peut-être un personnage du jeu ou un autre joueur ; ou qui parle du physique ou de la vie privée de quelqu'un ;
- 4 à 6 : vague (elle conviendrait à presque n'importe quel clip) ou simple résumé de ce qu'on vient d'entendre ;
- 7 à 10 : juste d'après l'extrait, précise, et elle aide à comprendre ou à apprécier la scène.
Sois sévère : une phrase fausse lue à voix haute fait fuir les spectateurs.
Réponds UNIQUEMENT en JSON : {{{keys}}}"""


def _json(content: str) -> dict:
    m = re.search(r"\{.*\}", content or "", re.S)
    data = json.loads(m.group(0)) if m else {}
    return data if isinstance(data, dict) else {}


def commentary(text: str, title: str, streamer: str, timeout: float = 180, skip: set[str] | frozenset[str] = frozenset()
               ) -> dict:
    """Commentaire d'un clip en 3 phrases (voir app/pipeline/commentary.py), {} si l'IA ne répond pas ou mal.
    Jamais écrit par l'IA du serveur : le 23/12, ses phrases étaient plates et parfois fausses (« ce qui montre son
    côté servi »). skip : IA en ligne à ne pas interroger (elles ont déjà mal répondu)."""
    if provider() != "ollama" or not text.strip():
        return {}
    try:
        return _json(_ask_ollama(COMMENT.format(text=text[:4000], title=title, streamer=streamer or "inconnu"),
                                 timeout=timeout, max_tokens=250, temperature=0.6, judge="write", skip=skip,
                                 local=False))
    except Exception as e:
        log.warning("Commentaire IA impossible : %s", e)
        return {}


def check_commentary(text: str, streamer: str, lines: dict[str, str], timeout: float = 180,
                     skip: set[str] | frozenset[str] = frozenset()) -> dict[str, float]:
    """Relecture du commentaire par une autre IA : note de chaque phrase sur 10 (juste, précise, utile), {} si elle
    ne répond pas."""
    if provider() != "ollama" or not lines:
        return {}
    prompt = COMMENT_CHECK.format(text=text[:4000], streamer=streamer or "inconnu",
                                  lines="\n".join(f"- {k} : {v}" for k, v in lines.items()),
                                  keys=", ".join(f'"{k}": <note>' for k in lines))
    try:
        data = _json(_ask_ollama(prompt, timeout=timeout, max_tokens=80, temperature=0.2, judge="write", skip=skip,
                                 model=rate_model()))
        return {k: note10(data[k]) for k in lines if k in data}
    except Exception as e:
        log.warning("Relecture du commentaire impossible : %s", e)
        return {}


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
