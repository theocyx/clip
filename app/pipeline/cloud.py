"""IA en ligne gratuites (API compatibles OpenAI) : Groq, Cerebras, NVIDIA, Mistral, Gemini, Z.ai, Cloudflare,
OpenRouter, Cohere, ou une autre.

Chaque question part chez le premier fournisseur disponible (ordre LLM_API_ORDER). Un fournisseur qui refuse
(quota gratuit épuisé, erreur, délai dépassé) est mis en pause (Retry-After s'il le donne, sinon LLM_API_PAUSE s)
et le suivant répond ; quand tous sont en pause, l'IA locale (tour gaming, Ollama) reprend. Les quotas gratuits
s'additionnent : plus il y a de clés dans le .env, plus de questions partent en ligne.

Le modèle de chaque fournisseur est choisi dans la liste de ses modèles (GET /models, relue toutes les 6 h) :
les noms changent souvent, une préférence absente passe à la suivante au lieu de casser. <NOM>_MODEL l'impose.
Un fournisseur qui ne publie pas sa liste utilise son modèle gratuit connu (Spec.fallback). Chaque nouvelle IA est
calibrée sur nos Shorts (app/pipeline/calibrate.py) : celles qui notent mal ne notent plus les clips.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field

import httpx

from ..config import get_settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Spec:
    name: str
    url: str
    prefs: tuple[str, ...]  # expressions régulières sur l'id du modèle, par ordre de préférence
    label: str = ""
    fallback: str = ""  # modèle pris quand le fournisseur ne publie pas sa liste (/models absent ou vide)


# Passerelles qui servent les modèles de plusieurs labos sous des noms à elles (« openai/gpt-oss-120b »,
# « gpt-oss-120b:free », « deepseek-ai/DeepSeek-V4.1-Flash »…) : on y cherche les mêmes gros modèles ouverts,
# du meilleur juge au plus petit, quel que soit le préfixe. free=True : seulement les modèles marqués gratuits
# (:free, -free, /free), les autres sont payants sur ces passerelles.
_FAMILIES = (r"gpt-oss-120b", r"deepseek-(chat-)?v[\d.]+(-flash)?", r"glm-[\d.]+(-flash)?",
             r"mistral-5-(flash|nano)[\w.-]*", r"kimi-k2[\w.-]*",
             r"qwen-?[\d.]+-235b[\w.-]*", r"llama-3\.3-70b[\w.-]*", r"gemma-?\d+-(31|27|26)b[\w.-]*",
             r"mistral-(medium|small)[\w.-]*", r"gpt-oss-20b")


def _gateway(free: bool = False, first: tuple[str, ...] = ()) -> tuple[str, ...]:
    tail = r"(:free|-free)" if free else r"(:free)?"
    return tuple(first) + tuple(rf"(?:[\w.~-]+/)*{f}{tail}" for f in _FAMILIES)


# Préférences : le plus gros modèle généraliste gratuit d'abord (meilleur juge), puis des repli plus petits.
SPECS = {
    "groq": Spec("groq", "https://api.groq.com/openai/v1",
                 (r"openai/gpt-oss-120b", r"llama-3\.3-70b-versatile", r"qwen.*32b", r"openai/gpt-oss-20b"), "Groq"),
    "cerebras": Spec("cerebras", "https://api.cerebras.ai/v1",
                     (r"gpt-oss-120b", r"qwen-3-235b.*instruct.*", r"llama-3\.3-70b", r"qwen-3-32b"), "Cerebras"),
    # Mistral 5 Flash (déc. 2026, poids ouverts, 422 Md de paramètres dont 24 actifs) : indice Artificial Analysis 40
    # contre 26 pour Mistral Large 4, et 2,5× plus rapide ; Nano (95 Md / 6,7 actifs) bat encore Large 4.
    "mistral": Spec("mistral", "https://api.mistral.ai/v1",
                    (r"mistral-5-flash", r"mistral-5-nano", r"mistral-large-latest", r"mistral-medium-latest",
                     r"mistral-small-latest"), "Mistral"),
    "gemini": Spec("gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
                   (r"(models/)?gemini-[\d.]+-flash", r"(models/)?gemini-flash-latest", r"(models/)?gemini-[\d.]+-flash-lite"),
                   "Gemini"),
    "openrouter": Spec("openrouter", "https://openrouter.ai/api/v1",
                       (r"openai/gpt-oss-120b:free", r"z-ai/glm-[\d.]+:free", r"deepseek/deepseek-chat.*:free",
                        r"deepseek/deepseek-v3.*:free", r"nvidia/nemotron-\d+-ultra.*:free",
                        r"meta-llama/llama-3\.3-70b-instruct:free", r"qwen/qwen3-235b.*:free",
                        r"google/gemma-\d+-31b-it:free", r"mistralai/.*:free",
                        r"openrouter/free"),  # dernier recours : routeur gratuit d'OpenRouter
                       "OpenRouter"),
    # build.nvidia.com : gros modèles ouverts gratuits pour le prototypage (≈ 40 requêtes/min), clé nvapi-…
    "nvidia": Spec("nvidia", "https://integrate.api.nvidia.com/v1",
                   (r"openai/gpt-oss-120b", r"deepseek-ai/deepseek-v[\d.]+", r"qwen/qwen3-235b-a22b.*",
                    r"moonshotai/kimi-k2-instruct.*", r"meta/llama-3\.3-70b-instruct"),
                   "NVIDIA", "openai/gpt-oss-120b"),
    # z.ai : modèles GLM « Flash » gratuits
    "zai": Spec("zai", "https://api.z.ai/api/paas/v4", (r"glm-[\d.]+-flash",), "Z.ai (GLM)", "glm-4.7-flash"),
    # Cloudflare Workers AI : 10 000 neurones/jour gratuits ; l'URL contient l'identifiant du compte
    "cloudflare": Spec("cloudflare", "https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1",
                       (r"@cf/openai/gpt-oss-120b", r"@cf/meta/llama-3\.3-70b-instruct-fp8-fast"),
                       "Cloudflare", "@cf/openai/gpt-oss-120b"),
    # Cohere : clé d'essai gratuite, 1 000 questions/mois
    "cohere": Spec("cohere", "https://api.cohere.ai/compatibility/v1", (r"command-a-\d{2}-\d{4}",), "Cohere",
                   "command-a-03-2025"),
    # --- Passerelles gratuites de github.com/KhairallahA/awesome-free-ai (déc. 2026) ---
    # Vercel AI Gateway : 5 $ offerts chaque mois ; on reste sur les modèles ouverts bon marché
    "vercel": Spec("vercel", "https://ai-gateway.vercel.sh/v1", _gateway(), "Vercel AI Gateway"),
    # Munito : 2 à 4 M jetons/jour gratuits (numéro de téléphone vérifié)
    "munito": Spec("munito", "https://api.munito.ai/inference/v1", _gateway(), "Munito"),
    # Gonka Broker : 1 M jetons/mois sur tous les modèles
    "gonka": Spec("gonka", "https://proxy.gonkabroker.com/v1", _gateway(), "Gonka"),
    # Inferbase : 5 000 questions/mois
    "inferbase": Spec("inferbase", "https://api.inferbase.ai/v1", _gateway(), "Inferbase"),
    # FreeInference : gratuit (recherche, questions et réponses gardées)
    "freeinference": Spec("freeinference", "https://freeinference.org/v1", _gateway(), "FreeInference"),
    # Logfare : 2 500 questions/jour (questions gardées)
    "logfare": Spec("logfare", "https://logfare.ai/v1", _gateway(), "Logfare"),
    # Merkium : modèles actuels gratuits, 30 questions/min
    "merkium": Spec("merkium", "https://chat.merkium.nl/api/v1", _gateway(), "Merkium"),
    # LLM.kiwi retirée le 22/12 : sans abonnement, seul son routeur « auto » répond, et il recopie la consigne
    # Zro (MoonMath) : DeepSeek V4.1 Flash gratuit chaque jour
    "zro": Spec("zro", "https://zro.moonmath.ai/v1", _gateway(), "Zro"),
    # Passerelles où seuls les modèles marqués gratuits le sont
    "kilo": Spec("kilo", "https://ai-gateway.kilo.ai/api/v1", _gateway(True, (r"kilo-auto/free",)), "Kilo",
                 "kilo-auto/free"),
    "routeway": Spec("routeway", "https://api.routeway.ai/v1", _gateway(True), "Routeway"),  # 200/jour
    "requesty": Spec("requesty", "https://router.requesty.ai/v1", _gateway(True), "Requesty"),  # 200/jour
    "anyapi": Spec("anyapi", "https://api.anyapi.ai/v1", _gateway(True), "AnyAPI"),  # 100 000 jetons/jour
    "bazaarlink": Spec("bazaarlink", "https://api.bazaarlink.ai/v1", _gateway(True), "BazaarLink"),  # 60 unités/jour
    # Together : un seul modèle gratuit (Ternary Bonsai 27B), tous les autres sont payants
    "together": Spec("together", "https://api.together.ai/v1", (r"(?:[\w.~-]+/)*[\w-]*bonsai[\w-]*27b[\w.-]*",),
                     "Together"),
}
MODELS_TTL = 6 * 3600
MAX_PAUSE = 6 * 3600


@dataclass
class State:
    pause_until: float = 0.0
    model: str = ""
    model_at: float = 0.0
    no_json: bool = False  # le modèle refuse response_format : on demande le JSON dans le texte seulement
    day: str = ""
    used: int = 0
    failed: int = 0
    refused: int = 0  # refus « trop de requêtes » (429) de suite
    last_error: str = ""
    strikes: int = 0  # réponses qui ne valent rien quand cette IA juge un clip (fausse pub, consigne recopiée)
    notes: dict[str, list[float]] = field(default_factory=dict)  # dernières notes brutes, par consigne
    judge_off: float = 0.0  # elle ne juge plus les clips jusqu'à cette heure (elle sert encore au reste)
    skip: dict[str, float] = field(default_factory=dict)  # modèles refusés à ce compte → jusqu'à quand les éviter
    lock: threading.Lock = field(default_factory=threading.Lock)


_STATE: dict[str, State] = {}
_LOCK = threading.Lock()


def _state(name: str) -> State:
    with _LOCK:
        return _STATE.setdefault(name, State())


def reset() -> None:
    """Oublie pauses, modèles et compteurs (tests, changement de .env)."""
    with _LOCK:
        _STATE.clear()


def _version_key(model_id: str) -> tuple:
    """Tri « naturel » : gemini-3.5-flash passe avant gemini-2.5-flash."""
    return tuple(int(x) if x.isdigit() else 0 for x in re.findall(r"\d+|\D+", model_id))


def pick_model(ids: list[str], prefs: tuple[str, ...]) -> str:
    """Premier motif de prefs qui correspond à un modèle disponible ; à motif égal, la version la plus haute.
    Les variantes preview / exp / image / tts / audio sont écartées quand une version stable existe."""
    bad = re.compile(r"(image|tts|audio|vision|embed|guard|safeguard|live|native|thinking)", re.I)
    for pat in prefs:
        rx = re.compile(rf"^{pat}(-(preview|exp|latest|\d{{2,}}).*)?$", re.I)  # variantes datées / preview
        found = [m for m in ids if rx.match(m) and not bad.search(m)]
        if found:
            stable = [m for m in found if not re.search(r"(preview|exp)", m, re.I)] or found
            return max(stable, key=_version_key).removeprefix("models/")
    return ""


@dataclass(frozen=True)
class Provider:
    name: str
    url: str
    key: str
    model: str  # imposé par le .env, sinon choisi dans /models
    prefs: tuple[str, ...]
    label: str
    fallback: str = ""


def providers() -> list[Provider]:
    """Fournisseurs configurés (clé présente), dans l'ordre LLM_API_ORDER, puis l'API « libre » LLM_API_*."""
    s = get_settings()
    out = []
    for name in [n.strip().lower() for n in s.llm_api_order.split(",") if n.strip()]:
        spec = SPECS.get(name)
        key = getattr(s, f"{name}_api_key", "") if spec else ""
        url = spec.url if spec else ""
        if "{account}" in url:
            account = getattr(s, f"{name}_account_id", "").strip()
            url = url.format(account=account) if account else ""  # identifiant du compte manquant : ignoré
        if spec and key and url:
            out.append(Provider(name, url, key, getattr(s, f"{name}_model", ""), spec.prefs, spec.label,
                                spec.fallback))
    if s.llm_api_url and s.llm_api_key and s.llm_api_model:
        out.append(Provider("custom", s.llm_api_url.rstrip("/"), s.llm_api_key, s.llm_api_model, (), "API perso"))
    return out


WRITERS = ("gemini", "mistral", "groq")  # les meilleures en français, demandées d'abord pour écrire le commentaire


def reserved(name: str) -> bool:
    """Gemini ne donne qu'une dizaine de réponses par jour : gardées pour écrire la voix qui commente les clips."""
    return name == "gemini" and get_settings().comment_share > 0


def configured() -> bool:
    return bool(providers())


SAME_NOTES = 8  # même note brute autant de fois de suite : l'IA ne lit pas les clips
STRIKES = 3  # réponses sans valeur de plus que de bonnes avant de ne plus laisser une IA juger les clips


def distrust(who: str, why: str) -> None:
    """La réponse de cette IA (« fournisseur|modèle ») sur un clip ne valait rien. Après STRIKES fois (une bonne
    réponse en efface une, voir credible), elle ne juge plus les clips pendant 6 h."""
    if not is_online(who):
        return
    st = _state(who.split("|")[0])
    with st.lock:
        st.strikes += 1
        off = st.strikes >= STRIKES
    if off:
        _stop_judging(who, why)


def is_online(who: str) -> bool:
    """« fournisseur|modèle » est une IA en ligne (pas celle du serveur ni de la tour)."""
    name = who.split("|")[0]
    return name in SPECS or name == "custom"


def _stop_judging(who: str, why: str) -> None:
    st = _state(who.split("|")[0])
    with st.lock:
        st.strikes, st.notes, st.judge_off = 0, {}, time.time() + MAX_PAUSE
    log.warning("IA en ligne %s : ne juge plus les clips pendant %s (%s)", who, _human(MAX_PAUSE), why)


def credible(who: str, kind: str, note: float) -> bool:
    """Retient la note brute donnée par cette IA. Faux si elle répond toujours la même : du 19 au 22/12, LLM.kiwi a
    donné 6,2 à 796 des 826 clips relus, et presque tous ont été recalés pour ça."""
    if not is_online(who):
        return True
    st = _state(who.split("|")[0])
    with st.lock:
        last = st.notes[kind] = [*st.notes.get(kind, []), note][-SAME_NOTES:]
        st.strikes = max(0, st.strikes - 1)
    if len(last) < SAME_NOTES or len(set(last)) > 1:
        return True
    _stop_judging(who, f"répond toujours {note:g}")
    return False


def ready(judge: str | None = None) -> bool:
    """Au moins un fournisseur configuré n'est pas en pause. judge ("rate"/"polish") : et le calibrage le laisse
    noter (son modèle déjà connu ; pas de requête /models ici)."""
    from . import calibrate
    now = time.time()
    for p in providers():
        st = _state(p.name)
        if st.pause_until > now or (judge != "write" and reserved(p.name)):
            continue
        if judge:
            if st.judge_off > now:
                continue
            model = p.model or st.model
            if model and not calibrate.usable(f"{p.name}|{model}", judge):
                continue  # modèle pas encore connu (aucune question posée) : rien ne dit qu'il est écarté
        return True
    return False


def _pause(p: Provider, seconds: float, why: str) -> None:
    st = _state(p.name)
    seconds = min(max(seconds, 5.0), MAX_PAUSE)
    with st.lock:
        first = time.time() >= st.pause_until
        st.pause_until = max(st.pause_until, time.time() + seconds)
        st.last_error, st.failed = why, st.failed + 1
    if first:
        log.warning("IA en ligne %s en pause %s (%s)", p.label, _human(seconds), why)


def _human(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.0f} min"


def _retry_after(r: httpx.Response) -> float:
    """Attente demandée par le fournisseur (en-tête Retry-After, ou x-ratelimit-reset-requests de Groq)."""
    for h in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        v = (r.headers.get(h) or "").strip()
        if not v:
            continue
        try:
            return float(v)
        except ValueError:
            pass
        # format Groq : « 2m59.56s », « 7.66s », « 1h2m »
        parts = re.findall(r"([\d.]+)(ms|h|m|s)", v)
        if parts:
            mult = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
            return sum(float(n) * mult[u] for n, u in parts)
    return 0.0


class NoModel(ValueError):
    """Aucun modèle de la liste du fournisseur ne correspond aux préférences : inutile de réessayer avant longtemps."""


def _model(p: Provider, timeout: float) -> str:
    if p.model:
        return p.model
    st = _state(p.name)
    if st.model and time.time() - st.model_at < MODELS_TTL:
        return st.model
    r = httpx.get(p.url + "/models", headers={"Authorization": f"Bearer {p.key}"}, timeout=min(timeout, 20))
    code = r.status_code
    if code in (401, 402, 403):
        _pause(p, MAX_PAUSE, f"HTTP {code}")  # clé refusée : alerte santé, inutile d'insister
    elif code == 429 or code >= 500:
        _pause(p, _retry_after(r) or get_settings().llm_api_busy_pause, f"HTTP {code}")
    ids: list[str] = []
    if r.is_success:
        try:
            data = r.json()
        except ValueError:
            data = {}
        rows = data.get("data") if isinstance(data, dict) else None
        ids = [str(m.get("id", "")) for m in rows if isinstance(m, dict)] if isinstance(rows, list) else []
    elif not (p.fallback and code in (404, 405)):
        r.raise_for_status()
    now = time.time()
    st.skip = {m: t for m, t in st.skip.items() if t > now}
    chosen = pick_model([m for m in ids if m.removeprefix("models/") not in st.skip], p.prefs)
    if not chosen and not ids and p.fallback:
        chosen = p.fallback  # liste non publiée : modèle connu de ce fournisseur
    if not chosen:
        raise NoModel(f"aucun modèle connu parmi {len(ids)} proposés ({', '.join(ids[:8])}…) : "
                      f"mettre {p.name.upper()}_MODEL")
    if chosen != st.model:
        log.info("IA en ligne %s : modèle %s", p.label, chosen)
    st.model, st.model_at = chosen, time.time()
    return chosen


def _extra(p: Provider, model: str) -> dict:
    """Réglages propres au fournisseur : réflexion courte (elle compte dans max_tokens et rallonge l'attente)."""
    if p.name == "openrouter":
        return {"reasoning": {"effort": "low"}}  # format unifié d'OpenRouter, ignoré par les modèles sans réflexion
    if "gpt-oss" in model:
        return {"reasoning_effort": "low"}
    if p.name == "gemini":
        return {"reasoning_effort": "none" if "2.5-flash" in model else "low"}
    if p.name == "zai":
        return {"thinking": {"type": "disabled"}}  # GLM réfléchit par défaut
    return {}


FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def _clean(content: str) -> str:
    """Retire un bloc ```json … ``` autour de la réponse et la réflexion <think>…</think> de certains modèles."""
    content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()
    m = FENCE.match(content)
    return m.group(1) if m else content


def _ask_one(p: Provider, prompt: str, timeout: float, max_tokens: int | None, json_mode: bool,
             temperature: float) -> str:
    s = get_settings()
    st = _state(p.name)
    model = _model(p, timeout)
    body = {"model": model, "temperature": temperature, "messages": [{"role": "user", "content": prompt}],
            **_extra(p, model)}
    if max_tokens:
        # modèles qui réfléchissent avant de répondre : la réflexion est comptée dans max_tokens, d'où la marge
        body["max_tokens"] = max_tokens * 4
    if json_mode and not st.no_json:
        body["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {p.key}"}
    url = p.url + "/chat/completions"
    r = httpx.post(url, json=body, headers=headers, timeout=timeout)
    if r.status_code == 400 and any(k in body for k in ("response_format", "reasoning_effort", "reasoning", "thinking")):
        # option refusée par ce modèle : on redemande sans (et on s'en souvient pour response_format)
        txt = r.text.lower()
        if "response_format" in body and ("response_format" in txt or "json" in txt):
            st.no_json = True
            body.pop("response_format")
        else:
            for k in ("reasoning_effort", "reasoning", "thinking"):
                body.pop(k, None)
        r = httpx.post(url, json=body, headers=headers, timeout=timeout)
    txt = r.text.lower() if r.status_code in (400, 403, 404) else ""
    if (txt and not p.model and model != p.fallback and "model" in txt
            and not re.search(r"api[ _-]?key|unauthori[sz]ed|invalid token|credential", txt)):
        # modèle listé mais refusé à ce compte (réservé aux offres payantes, préversion…) : le suivant des
        # préférences le remplace dès la prochaine question, sans mettre tout le fournisseur en pause
        st.skip[model] = time.time() + MAX_PAUSE
        st.model_at = 0.0
        log.info("IA en ligne %s : modèle %s refusé (HTTP %s), modèle suivant", p.label, model, r.status_code)
    elif r.status_code == 404 and not p.model and model == p.fallback:
        _pause(p, MAX_PAUSE, f"modèle {model} introuvable : mettre {p.name.upper()}_MODEL")
    elif r.status_code == 404 and not p.model:
        st.model_at = 0.0  # modèle retiré entre deux lectures de /models : rechoisi à la prochaine question
    elif r.status_code in (401, 402, 403, 404, 408, 409, 429) or r.status_code >= 500:
        code = r.status_code
        wait = _retry_after(r) if code in (429, 503) else 0.0
        if code in (401, 402, 403):
            default = MAX_PAUSE  # clé refusée / pas de crédit : inutile d'insister avant longtemps
        elif code in (404, 429):
            default = s.llm_api_pause  # modèle imposé absent, quota épuisé
        else:
            default = s.llm_api_busy_pause  # surcharge passagère (5xx, 408, 409) : on réessaie vite
        if code == 429:
            # OpenRouter annonce « Retry-After: 5 » même quota du jour épuisé (22/12 : 2 038 refus en 4 jours) :
            # l'attente double à chaque refus de suite, jusqu'à 1 h
            st.refused += 1
            wait = max(wait or default, min(3600.0, 15.0 * 2 ** min(st.refused - 1, 8)) if st.refused > 1 else 0.0)
        _pause(p, wait or default, f"HTTP {code}")
    r.raise_for_status()
    data = r.json()
    choice = (data.get("choices") or [{}])[0]
    content = _clean((choice.get("message") or {}).get("content") or "")
    if not content:
        raise ValueError(f"réponse vide ({choice.get('finish_reason') or 'sans raison'})")
    today = time.strftime("%Y-%m-%d")
    with st.lock:
        if st.day != today:
            if st.day:
                log.info("IA en ligne %s : %d question(s) le %s", p.label, st.used, st.day)
            st.day, st.used = today, 0
        st.used += 1
        st.refused = 0
    return content


_TL = threading.local()


def last_who() -> str:
    """« fournisseur|modèle » qui a donné la dernière réponse de ce fil ("" si aucune)."""
    return getattr(_TL, "who", "")


def ask(prompt: str, timeout: float = 120, max_tokens: int | None = None, json_mode: bool = True,
        temperature: float = 0.5, only: str | None = None, judge: str | None = None,
        skip: frozenset[str] | set[str] = frozenset()) -> str | None:
    """Réponse du premier fournisseur disponible, None si aucun n'a répondu (l'appelant passe à l'IA locale).
    only : ce fournisseur seulement (calibrage). judge : "rate" (note) ou "polish" (relecture) : les IA que le
    calibrage écarte pour cette consigne (elles ne distinguent pas nos bons Shorts des mauvais) sont sautées.
    judge="write" : écriture du commentaire, WRITERS d'abord (le calibrage mesure l'art de noter, pas d'écrire).
    skip : fournisseurs à sauter pour cette question (leur réponse ne valait rien)."""
    from . import calibrate
    s = get_settings()
    timeout = min(timeout, s.llm_api_timeout)
    _TL.who = ""
    todo = providers()
    if judge == "write":
        todo.sort(key=lambda p: WRITERS.index(p.name) if p.name in WRITERS else len(WRITERS))
    for p in todo:
        if (only and p.name != only) or p.name in skip or (judge != "write" and reserved(p.name)):
            continue
        if _state(p.name).pause_until > time.time():
            continue
        if judge:
            if _state(p.name).judge_off > time.time():
                continue
            try:
                known = _model(p, timeout)  # liste des modèles en cache : pas de requête en plus
            except Exception:  # noqa: BLE001
                known = ""  # l'erreur réapparaîtra (et mettra le fournisseur en pause) dans _ask_one
            if known and not calibrate.usable(f"{p.name}|{known}", judge):
                continue
        try:
            out = _ask_one(p, prompt, timeout, max_tokens, json_mode, temperature)
            _TL.who = f"{p.name}|{p.model or _state(p.name).model}"
            return out
        except httpx.HTTPStatusError as e:
            log.info("IA en ligne %s : HTTP %s, fournisseur suivant", p.label, e.response.status_code)
        except NoModel as e:
            _pause(p, MAX_PAUSE, str(e)[:300])
        except Exception as e:  # noqa: BLE001
            # délai dépassé, réseau, JSON illisible : pause courte, puis le suivant
            if _state(p.name).pause_until <= time.time():
                _pause(p, s.llm_api_pause, f"{type(e).__name__}: {e}"[:160])
    return None


def status() -> list[dict]:
    """État de chaque fournisseur configuré (tableau de bord, diagnostic)."""
    now = time.time()
    out = []
    for p in providers():
        st = _state(p.name)
        out.append({"name": p.name, "label": p.label, "model": p.model or st.model,
                    "paused_s": max(0, round(st.pause_until - now)), "used_today": st.used if st.day ==
                    time.strftime("%Y-%m-%d") else 0, "failed": st.failed, "last_error": st.last_error})
    return out
