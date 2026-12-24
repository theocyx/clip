"""IA en ligne gratuites (app/pipeline/cloud.py) : toutes les questions passent par elles, un fournisseur qui
refuse est mis en pause et le suivant répond, l'IA locale ne sert que de secours."""
import json
import time

import httpx
import pytest

from app import health
from app.config import get_settings
from app.pipeline import cloud, llm, process

MODELS = {
    "https://api.groq.com/openai/v1": ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-safeguard-20b"],
    "https://api.mistral.ai/v1": ["mistral-small-latest", "mistral-medium-latest"],
    "https://generativelanguage.googleapis.com/v1beta/openai": [
        "models/gemini-2.5-flash", "models/gemini-3.5-flash", "models/gemini-3.5-flash-preview-tts",
        "models/gemini-4.0-flash-preview", "models/gemini-3.5-flash-lite"],
}


def resp(code, data=None, headers=None, url="https://x"):
    return httpx.Response(code, json=data if data is not None else {}, headers=headers or {},
                          request=httpx.Request("POST", url))


def answer(text, reason="stop"):
    return resp(200, {"choices": [{"message": {"content": text}, "finish_reason": reason}]})


@pytest.fixture
def net(monkeypatch):
    """Faux Internet : chaque fournisseur répond via handlers[nom], Ollama répond « local »."""
    s = get_settings()
    for name in cloud.SPECS:
        monkeypatch.setattr(s, f"{name}_api_key", "")
        monkeypatch.setattr(s, f"{name}_model", "")
    monkeypatch.setattr(s, "groq_api_key", "gk")
    monkeypatch.setattr(s, "mistral_api_key", "mk")
    monkeypatch.setattr(s, "llm_api_order", "groq,cerebras,mistral,gemini,openrouter")
    monkeypatch.setattr(s, "llm_api_url", "")
    monkeypatch.setattr(s, "gpu_llm", False)
    monkeypatch.setattr(s, "ollama_url", "http://ollama")
    monkeypatch.setattr(s, "llm_api_pause", 600)
    cloud.reset()
    calls, bodies = [], []
    handlers = {"groq": lambda body: answer('{"score": 8.5}'), "mistral": lambda body: answer('{"score": 7}'),
                "gemini": lambda body: answer('{"score": 9}')}

    def name_of(url):
        return next(n for n, sp in cloud.SPECS.items() if url.startswith(sp.url))

    def get(url, headers=None, timeout=None):
        calls.append(("GET", url))
        base = url.removesuffix("/models")
        return resp(200, {"data": [{"id": m} for m in MODELS[base]]})

    def post(url, json=None, headers=None, timeout=None):
        if url.startswith("http://ollama"):
            calls.append(("POST", "ollama"))
            return resp(200, {"response": '{"score": 6}'})
        n = name_of(url)
        calls.append(("POST", n))
        bodies.append((n, dict(json), headers))
        return handlers[n](json)

    monkeypatch.setattr(cloud.httpx, "get", get)
    monkeypatch.setattr(cloud.httpx, "post", post)
    monkeypatch.setattr(llm.httpx, "post", post)
    yield calls, bodies, handlers
    cloud.reset()


def posts(calls):
    return [c[1] for c in calls if c[0] == "POST"]


def test_every_question_goes_online_first(net):
    calls, bodies, _ = net
    assert llm._ask_ollama("p", priority=0) == '{"score": 8.5}'
    assert llm._ask_ollama("p", priority=2, max_tokens=100) == '{"score": 8.5}'  # titres, actus… aussi
    assert posts(calls) == ["groq", "groq"]
    name, body, headers = bodies[-1]
    assert headers["Authorization"] == "Bearer gk"
    assert body["model"] == "openai/gpt-oss-120b"  # préféré au llama, même si listé après
    assert body["response_format"] == {"type": "json_object"} and body["reasoning_effort"] == "low"
    assert body["max_tokens"] == 400
    assert ("GET", "https://api.groq.com/openai/v1/models") in calls
    assert sum(1 for c in calls if c[0] == "GET") == 1  # liste des modèles gardée en cache
    assert llm.provider() == "ollama" and llm.api_ready()


def test_quota_rotates_to_next_provider_then_local(net):
    calls, _, handlers = net
    handlers["groq"] = lambda body: resp(429, {"error": "quota"}, {"retry-after": "120"})
    assert llm._ask_ollama("p") == '{"score": 7}'  # Mistral prend le relais
    left = cloud._state("groq").pause_until - time.time()
    assert 100 < left <= 121
    calls.clear()
    assert llm._ask_ollama("p") == '{"score": 7}'
    assert posts(calls) == ["mistral"]  # Groq en pause : plus sollicité
    handlers["mistral"] = lambda body: resp(503)
    assert llm._ask_ollama("p") == '{"score": 6}'  # tous en pause : l'IA du serveur
    assert not llm.api_ready()
    assert posts(calls)[-1] == "ollama"


def test_overloaded_provider_short_pause(net):
    calls, _, handlers = net
    handlers["groq"] = lambda body: resp(503, {"error": "overloaded"})
    assert llm._ask_ollama("p") == '{"score": 7}'  # Mistral prend le relais
    left = cloud._state("groq").pause_until - time.time()
    assert 50 < left <= 61  # surcharge passagère : pause courte (LLM_API_BUSY_PAUSE)
    handlers["mistral"] = lambda body: resp(503, {"error": "overloaded"}, {"retry-after": "20"})
    assert llm._ask_ollama("p") == '{"score": 6}'  # tous en pause : l'IA du serveur
    left = cloud._state("mistral").pause_until - time.time()
    assert 15 < left <= 21  # Retry-After respecté aussi sur un 503


def test_groq_reset_header_and_formats():
    r = httpx.Response(429, headers={"x-ratelimit-reset-requests": "2m59.56s"})
    assert abs(cloud._retry_after(r) - 179.56) < 0.01
    assert cloud._retry_after(httpx.Response(429, headers={"retry-after": "7"})) == 7
    assert cloud._retry_after(httpx.Response(429, headers={"x-ratelimit-reset-tokens": "1h2m"})) == 3720
    assert cloud._retry_after(httpx.Response(429)) == 0


def test_pick_model_prefers_stable_newest():
    gem = MODELS["https://generativelanguage.googleapis.com/v1beta/openai"]
    assert cloud.pick_model(gem, cloud.SPECS["gemini"].prefs) == "gemini-3.5-flash"
    assert cloud.pick_model(["gemini-4.0-flash-preview"], cloud.SPECS["gemini"].prefs) == "gemini-4.0-flash-preview"
    assert cloud.pick_model(["a", "b"], cloud.SPECS["groq"].prefs) == ""
    assert cloud.pick_model(MODELS["https://api.mistral.ai/v1"], cloud.SPECS["mistral"].prefs) == "mistral-medium-latest"
    ors = ["x/y:free", "meta-llama/llama-3.3-70b-instruct:free", "openai/gpt-oss-120b"]  # payant : pas « :free »
    assert cloud.pick_model(ors, cloud.SPECS["openrouter"].prefs) == "meta-llama/llama-3.3-70b-instruct:free"
    ors = ["liquid/lfm-3-1.7b:free", "z-ai/glm-5.3:free", "~z-ai/glm-latest:free", "google/gemma-4-31b-it:free",
           "nvidia/nemotron-3-ultra-550b-a55b:free", "openrouter/free", "z-ai/glm-5.3"]
    assert cloud.pick_model(ors, cloud.SPECS["openrouter"].prefs) == "z-ai/glm-5.3:free"
    assert cloud.pick_model(["x:free", "openrouter/free"], cloud.SPECS["openrouter"].prefs) == "openrouter/free"
    gem = ["models/gemini-2.5-flash", "models/gemini-3-flash-preview", "models/gemini-3.5-flash", "models/gemini-3.8-flash",
           "models/gemini-3.1-flash-lite", "models/gemini-flash-latest", "models/gemini-omni-1.2-flash"]
    assert cloud.pick_model(gem, cloud.SPECS["gemini"].prefs) == "gemini-3.8-flash"
    assert cloud.pick_model(["inkling-2-small", "qwen-3.8-27b", "gpt-oss-120b"], cloud.SPECS["cerebras"].prefs) == "gpt-oss-120b"


def test_unknown_models_pause_provider_long(net):
    url = cloud.SPECS["groq"].url
    old = MODELS[url]
    MODELS[url] = ["inconnu-1"]
    try:
        assert llm._ask_ollama("p") == '{"score": 7}'  # Mistral répond à la place
        st = cloud._state("groq")
        assert st.pause_until - time.time() > 3 * 3600
        assert "GROQ_MODEL" in st.last_error
    finally:
        MODELS[url] = old


def test_json_mode_refused_is_remembered(net):
    calls, bodies, handlers = net
    handlers["groq"] = lambda body: (resp(400, {"error": {"message": "response_format json_object not supported"}})
                                     if "response_format" in body else answer('```json\n{"score": 8}\n```'))
    assert llm._ask_ollama("p") == '{"score": 8}'  # bloc ```json retiré
    assert llm._ask_ollama("p") == '{"score": 8}'
    assert [("response_format" in b) for n, b, h in bodies] == [True, False, False]


def test_empty_or_broken_answer_falls_through(net):
    calls, _, handlers = net
    handlers["groq"] = lambda body: answer("", reason="length")
    assert llm._ask_ollama("p") == '{"score": 7}'
    assert cloud._state("groq").pause_until > time.time()
    assert "length" in cloud._state("groq").last_error


def test_timeout_pauses_provider(net):
    calls, _, handlers = net

    def slow(body):
        raise httpx.ReadTimeout("trop long")
    handlers["groq"] = slow
    assert llm._ask_ollama("p") == '{"score": 7}'
    assert cloud._state("groq").pause_until - time.time() > 500


def test_imposed_model_and_custom_api(net, monkeypatch):
    calls, bodies, handlers = net
    s = get_settings()
    monkeypatch.setattr(s, "groq_model", "llama-3.3-70b-versatile")
    monkeypatch.setattr(s, "mistral_api_key", "")
    monkeypatch.setattr(s, "llm_api_order", "mistral,groq")
    assert llm._ask_ollama("p") == '{"score": 8.5}'
    assert bodies[-1][1]["model"] == "llama-3.3-70b-versatile" and "reasoning_effort" not in bodies[-1][1]
    assert not [c for c in calls if c[0] == "GET"]  # modèle imposé : pas de liste
    assert [p.name for p in cloud.providers()] == ["groq"]
    monkeypatch.setattr(s, "llm_api_url", "https://perso/v1/")
    monkeypatch.setattr(s, "llm_api_key", "pk")
    monkeypatch.setattr(s, "llm_api_model", "m")
    assert [(p.name, p.url) for p in cloud.providers()] == [("groq", cloud.SPECS["groq"].url), ("custom", "https://perso/v1")]


def test_auth_refused_long_pause_and_alert(net, monkeypatch):
    calls, _, handlers = net
    handlers["groq"] = lambda body: resp(401, {"error": "bad key"})
    assert llm._ask_ollama("p") == '{"score": 7}'
    assert cloud._state("groq").pause_until - time.time() > 3600
    monkeypatch.setattr(health, "ping", lambda url, timeout=5: True)
    assert "Groq" in health.worker_problems().get("cloud_auth", "")


def test_no_key_means_local_only(net, monkeypatch):
    calls, _, _ = net
    s = get_settings()
    monkeypatch.setattr(s, "groq_api_key", "")
    monkeypatch.setattr(s, "mistral_api_key", "")
    assert not cloud.configured() and not llm.api_ready()
    assert llm._ask_ollama("p") == '{"score": 6}'
    assert posts(calls) == ["ollama"]
    assert process.pool_factor(s) == s.llm_pool_factor


def test_more_candidates_when_online(net):
    s = get_settings()
    assert process.pool_factor(s) == s.llm_pool_factor_api > s.llm_pool_factor


def test_rate_end_to_end_with_cut(net):
    """Une vraie notation de clip (avec choix du découpage) répondue par l'IA en ligne."""
    _, bodies, handlers = net
    out = {"score": 8.4, "title": "Il rate tout", "hook": "Regardez", "question": "Vous auriez fait quoi ?",
           "quote": "", "debut": 2, "fin": 4}
    handlers["groq"] = lambda body: answer(json.dumps(out, ensure_ascii=False))
    rated = llm.rate("[1] (0 s) a\n[2] (3 s) b\n[3] (6 s) c\n[4] (9 s) d", "GTA 6", cut={"a": 1, "b": 4, "lo": 61, "hi": 75})
    assert rated is not None and rated[0] >= 7 and rated[5] == (2, 4)


def _one(monkeypatch, name, models_resp, chat):
    """Un seul fournisseur configuré, réponses de /models et /chat/completions imposées."""
    s = get_settings()
    for n in cloud.SPECS:
        monkeypatch.setattr(s, f"{n}_api_key", "")
        monkeypatch.setattr(s, f"{n}_model", "")
    monkeypatch.setattr(s, f"{name}_api_key", "k")
    monkeypatch.setattr(s, "llm_api_order", name)
    monkeypatch.setattr(s, "llm_api_url", "")
    monkeypatch.setattr(s, "gpu_llm", False)
    monkeypatch.setattr(s, "ollama_url", "http://ollama")
    cloud.reset()
    sent = []

    def get(url, headers=None, timeout=None):
        sent.append(("GET", url, None))
        return models_resp

    def post(url, json=None, headers=None, timeout=None):
        if url.startswith("http://ollama"):
            sent.append(("POST", "ollama", None))
            return resp(200, {"response": '{"score": 6}'})
        sent.append(("POST", url, dict(json)))
        return chat(json)

    monkeypatch.setattr(cloud.httpx, "get", get)
    monkeypatch.setattr(cloud.httpx, "post", post)
    monkeypatch.setattr(llm.httpx, "post", post)
    return sent


def test_new_providers_models():
    sp = cloud.SPECS
    nv = ["meta/llama-3.3-70b-instruct", "openai/gpt-oss-120b", "nvidia/llama-3.1-nemoguard-8b-content-safety"]
    assert cloud.pick_model(nv, sp["nvidia"].prefs) == "openai/gpt-oss-120b"
    assert cloud.pick_model(["deepseek-ai/deepseek-v3.1", "meta/llama-3.3-70b-instruct"],
                            sp["nvidia"].prefs) == "deepseek-ai/deepseek-v3.1"
    assert cloud.pick_model(["glm-4.5-flash", "glm-4.7-flash", "glm-4.6v-flash", "glm-5"], sp["zai"].prefs) == "glm-4.7-flash"
    assert cloud.pick_model(["@cf/meta/llama-3.3-70b-instruct-fp8-fast"], sp["cloudflare"].prefs) == \
        "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
    assert all(s.fallback for n, s in sp.items() if n in ("nvidia", "zai", "cloudflare", "cohere"))


def test_unlisted_models_use_fallback_and_glm_thinks_less(monkeypatch):
    sent = _one(monkeypatch, "zai", resp(404, {"error": "not found"}), lambda body: answer('{"score": 8}'))
    assert llm._ask_ollama("p") == '{"score": 8}'
    _, url, body = sent[-1]
    assert url == "https://api.z.ai/api/paas/v4/chat/completions"
    assert body["model"] == "glm-4.7-flash" and body["thinking"] == {"type": "disabled"}
    cloud.reset()


def test_cohere_without_model_list(monkeypatch):
    sent = _one(monkeypatch, "cohere", resp(200, {"models": []}), lambda body: answer('{"score": 8}'))
    assert llm._ask_ollama("p") == '{"score": 8}'
    assert sent[-1][2]["model"] == "command-a-03-2025"
    cloud.reset()


def test_cloudflare_needs_account_id(monkeypatch):
    sent = _one(monkeypatch, "cloudflare", resp(404), lambda body: answer('{"score": 8}'))
    s = get_settings()
    monkeypatch.setattr(s, "cloudflare_account_id", "")
    assert cloud.providers() == []  # clé sans identifiant de compte : ignoré
    monkeypatch.setattr(s, "cloudflare_account_id", "abc123")
    assert llm._ask_ollama("p") == '{"score": 8}'
    _, url, body = sent[-1]
    assert url == "https://api.cloudflare.com/client/v4/accounts/abc123/ai/v1/chat/completions"
    assert body["model"] == "@cf/openai/gpt-oss-120b"
    cloud.reset()


def test_thinking_option_refused_is_dropped(monkeypatch):
    def chat(body):
        if "thinking" in body:
            return resp(400, {"error": {"message": "unknown field thinking"}})
        return answer('{"score": 8}')
    sent = _one(monkeypatch, "zai", resp(404), chat)
    assert llm._ask_ollama("p") == '{"score": 8}'
    assert "thinking" not in sent[-1][2]
    cloud.reset()


def test_fallback_model_gone_pauses_long(monkeypatch):
    _one(monkeypatch, "zai", resp(404), lambda body: resp(404, {"error": "model not found"}))
    assert llm._ask_ollama("p") == '{"score": 6}'  # IA du serveur
    st = cloud._state("zai")
    assert st.pause_until - time.time() > 3 * 3600 and "ZAI_MODEL" in st.last_error
    cloud.reset()


def test_key_refused_on_model_list_pauses_and_alerts(monkeypatch):
    sent = _one(monkeypatch, "nvidia", resp(401, {"error": "bad key"}), lambda body: answer('{"score": 8}'))
    assert llm._ask_ollama("p") == '{"score": 6}'
    assert cloud._state("nvidia").pause_until - time.time() > 3600
    assert llm._ask_ollama("p") == '{"score": 6}'
    assert sum(1 for m, *_ in sent if m == "GET") == 1  # en pause : plus de requête
    assert "NVIDIA" in health.worker_problems().get("cloud_auth", "")
    cloud.reset()


def test_gateways_pick_big_open_models():
    sp = cloud.SPECS
    pick = cloud.pick_model
    vercel = ["openai/gpt-5", "anthropic/claude-x", "openai/gpt-oss-20b", "openai/gpt-oss-120b", "meta/llama-3.3-70b"]
    assert pick(vercel, sp["vercel"].prefs) == "openai/gpt-oss-120b"
    assert pick(["deepseek-ai/DeepSeek-V4.1-Flash", "Qwen/Qwen3-235B-A22B-Instruct-2507"], sp["zro"].prefs) == \
        "deepseek-ai/DeepSeek-V4.1-Flash"
    assert pick(["moonshotai/kimi-k2-thinking", "Qwen/Qwen3-235B-A22B-Instruct-2507"], sp["gonka"].prefs) == \
        "Qwen/Qwen3-235B-A22B-Instruct-2507"  # variante « thinking » écartée
    # passerelles gratuites : jamais un modèle payant, même s'il est meilleur
    rw = ["openai/gpt-oss-120b", "deepseek/deepseek-v4.1-flash:free", "z-ai/glm-5.3:free"]
    assert pick(rw, sp["routeway"].prefs) == "deepseek/deepseek-v4.1-flash:free"
    assert pick(["openai/gpt-oss-120b", "gpt-4o"], sp["requesty"].prefs) == ""
    assert pick(["kilo-auto/free", "z-ai/glm-5.3:free"], sp["kilo"].prefs) == "kilo-auto/free"
    assert pick(["meta-llama/Llama-3.3-70B-Instruct-Turbo", "prism-ml/Ternary-Bonsai-27B"], sp["together"].prefs) == \
        "prism-ml/Ternary-Bonsai-27B"
    assert pick(["google/gemma-4-31b-it-free", "liquid/lfm-3-1.7b-free"], sp["anyapi"].prefs) == "google/gemma-4-31b-it-free"


def test_every_provider_has_settings_and_https():
    s = get_settings()
    for name, spec in cloud.SPECS.items():
        assert spec.url.startswith("https://") and spec.label
        assert hasattr(s, f"{name}_api_key") and hasattr(s, f"{name}_model")
        assert name in s.llm_api_order.split(",")
    assert len(set(s.llm_api_order.split(","))) == len(s.llm_api_order.split(","))


def test_gateway_end_to_end(monkeypatch):
    sent = _one(monkeypatch, "routeway",
                resp(200, {"data": [{"id": "openai/gpt-oss-120b"}, {"id": "z-ai/glm-5.3:free"}]}),
                lambda body: answer('{"score": 8}'))
    assert llm._ask_ollama("p") == '{"score": 8}'
    _, url, body = sent[-1]
    assert url == "https://api.routeway.ai/v1/chat/completions" and body["model"] == "z-ai/glm-5.3:free"
    cloud.reset()


def test_mistral_prefers_mistral_5():
    ids = ["mistral-large-latest", "mistral-medium-latest", "mistral-5-nano", "mistral-5-flash", "mistral-small-latest"]
    assert cloud.pick_model(ids, cloud.SPECS["mistral"].prefs) == "mistral-5-flash"
    assert cloud.pick_model(["mistral-large-latest", "mistral-5-nano-2612"], cloud.SPECS["mistral"].prefs) == \
        "mistral-5-nano-2612"
    assert cloud.pick_model(["mistral-medium-latest", "mistral-large-latest"], cloud.SPECS["mistral"].prefs) == \
        "mistral-large-latest"
    assert cloud.pick_model(["mistralai/mistral-5-flash:free", "meta-llama/llama-3.3-70b-instruct:free"],
                            cloud.SPECS["routeway"].prefs) == "mistralai/mistral-5-flash:free"


def test_model_refused_to_account_falls_to_next_model(monkeypatch):
    def chat(body):
        if body["model"] == "mistral-5-flash":
            return resp(403, {"message": "Model mistral-5-flash is not available on your plan"})
        return answer('{"score": 8}')
    sent = _one(monkeypatch, "mistral", resp(200, {"data": [{"id": "mistral-5-flash"}, {"id": "mistral-5-nano"}]}), chat)
    assert llm._ask_ollama("p") == '{"score": 6}'  # cette question : IA locale
    st = cloud._state("mistral")
    assert st.pause_until <= time.time()  # Mistral pas en pause
    assert llm._ask_ollama("p") == '{"score": 8}'
    assert sent[-1][2]["model"] == "mistral-5-nano"
    cloud.reset()


def test_bad_key_still_pauses_long(monkeypatch):
    _one(monkeypatch, "mistral", resp(200, {"data": [{"id": "mistral-5-flash"}]}),
         lambda body: resp(403, {"message": "Invalid API key for model access"}))
    assert llm._ask_ollama("p") == '{"score": 6}'
    assert cloud._state("mistral").pause_until - time.time() > 3600
    cloud.reset()


HUNT = "On va chasser les iguanes les gars, regarde il est énorme celui-là, je vais le choper"
PUB = '{"pub": true, "score": 1, "title": "T"}'


def test_one_ai_can_not_call_it_an_ad_alone(net):
    """22/12 : une seule IA prenait des scènes de chasse pour de la pub, 77 moments jetés en 1 h 50."""
    calls, _, handlers = net
    handlers["groq"] = lambda body: answer(PUB)
    assert llm.rate(HUNT, "GTA 6", "ollama")[0] == 7  # Mistral tranche
    assert posts(calls) == ["groq", "mistral"]
    assert cloud._state("groq").strikes == 1
    handlers["mistral"] = lambda body: answer(PUB)
    assert llm.rate(HUNT, "GTA 6", "ollama")[0] == 0  # deux IA d'accord : pub
    assert cloud._state("groq").strikes == 1  # elle avait raison cette fois
    calls.clear()
    handlers["mistral"] = lambda body: answer('{"score": 7}')
    assert llm.rate("Merci à Untel, code promo MICHOU, le lien est en description", "GTA 6", "ollama")[0] == 0
    assert posts(calls) == ["groq"]  # le texte parle de pub : une IA suffit


def test_ai_wrong_three_times_stops_judging(net):
    calls, _, handlers = net
    handlers["groq"] = lambda body: answer(PUB)
    for _ in range(3):
        assert llm.rate(HUNT, "GTA 6", "ollama")[0] == 7
    calls.clear()
    assert llm.rate(HUNT, "GTA 6", "ollama")[0] == 7 and posts(calls) == ["mistral"]
    calls.clear()
    assert llm._ask_ollama("titre ?") == PUB and posts(calls) == ["groq"]  # elle répond encore au reste
    cloud._state("mistral").pause_until = time.time() + 60
    assert not llm.api_ready("rate") and llm.api_ready()


def test_good_answers_erase_mistakes(net):
    _, _, handlers = net
    out = iter([PUB, '{"score": 8}'] * 4)
    handlers["groq"] = lambda body: answer(next(out))
    for _ in range(8):
        assert llm.rate(HUNT, "GTA 6", "ollama")[0] in (7, 8)
    assert cloud._state("groq").judge_off == 0


def test_unreadable_answer_goes_to_the_next_ai(net):
    calls, _, handlers = net
    handlers["groq"] = lambda body: answer("je ne sais pas")
    assert llm.rate(HUNT, "GTA 6", "ollama")[0] == 7
    assert posts(calls) == ["groq", "mistral"]  # avant : deux fois la même question à Groq, puis abandon


GOOD = {"pub": False, "score": 7, "criteres": {"accroche": 7, "autonome": 7, "emotion": 7, "chute": 7}, "title": "T"}


def test_ai_that_copies_the_instructions_is_ignored(net):
    """Réponses réelles de LLM.kiwi le 22/12 : critères en mots, titre d'un de nos anciens clips."""
    calls, _, handlers = net
    lessons = "Titres / accroches de nos clips qui ont le plus marché :\n- « Sackzi rencontre des chats bleus » / « Oh »"
    handlers["mistral"] = lambda body: answer(json.dumps(GOOD))
    for bad in ({"criteres": {"accroche": "7 à 10 mots", "autonome": "0", "emotion": "drôle", "chute": "punchline"}},
                {"title": "Sackzi rencontre des chats bleus"}):
        cloud.reset()
        calls.clear()
        handlers["groq"] = lambda body, bad=bad: answer(json.dumps({**GOOD, "score": 6.2, **bad}))
        assert llm.rate(HUNT, "GTA 6", "ollama", guidance=lessons)[0] == 7
        assert llm.polish(HUNT, "Titre actuel du clip", guidance=lessons)[0] == 7
        assert posts(calls) == ["groq", "mistral"] * 2 and cloud._state("groq").strikes == 2
    # garder le titre actuel du clip est permis, même s'il figure dans la consigne
    assert llm.polish(HUNT, "Sackzi rencontre des chats bleus", guidance=lessons)[0] == 6.6


def test_ai_that_always_gives_the_same_note_is_ignored(net):
    """Du 19 au 22/12, LLM.kiwi a relu 826 moments et donné 6,2 à 796 d'entre eux."""
    calls, _, handlers = net
    handlers["groq"] = lambda body: answer('{"score": 6.2}')
    notes = [llm.polish(f"{HUNT} {i}", "titre")[0] for i in range(cloud.SAME_NOTES + 2)]
    assert notes == [6.2] * (cloud.SAME_NOTES - 1) + [7] * 3
    assert not cloud.ready("polish") or cloud._state("groq").judge_off > time.time()
    cloud.reset()
    seq = iter([6.2] * 7 + [6.3] + [6.2] * 7)
    handlers["groq"] = lambda body: answer(json.dumps({"score": next(seq)}))
    assert [llm.polish(HUNT, "titre")[0] for _ in range(15)].count(7) == 0  # notes proches mais pas figées


def test_commentary_is_written_by_a_strong_ai_or_not_at_all(net, monkeypatch):
    calls, _, handlers = net
    s = get_settings()
    monkeypatch.setattr(s, "gemini_api_key", "k")
    monkeypatch.setattr(s, "comment_share", 0.25)
    text = '{"intro": "a", "milieu": "b", "fin": "c", "apres": 1}'
    handlers["gemini"] = lambda body: answer(text)
    assert llm.rate(HUNT, "GTA 6", "ollama") and "gemini" not in posts(calls)  # ses 10 réponses par jour sont gardées
    calls.clear()
    assert llm.commentary("[1] il vole", "t", "Michou")["intro"] == "a" and posts(calls) == ["gemini"]
    for name in ("groq", "mistral", "gemini"):
        handlers[name] = lambda body: resp(503)
    calls.clear()
    monkeypatch.setattr(llm, "provider", lambda: "ollama")
    assert llm.commentary("[1] il vole", "t", "Michou") == {} and posts(calls) == ["gemini", "mistral", "groq"]
    assert llm.check_commentary("il vole", "Michou", {"intro": "Il vole."}) == {} and posts(calls)[-1] == "ollama"


def test_clip_with_a_voice_written_by_the_server_is_withdrawn(monkeypatch):
    from app import curate
    monkeypatch.setattr(get_settings(), "comment_share", 0.25)
    from app.pipeline import commentary
    from app.models import Clip, Video
    clip, video = Clip(video_id=1, group="g", start=0, end=40, title="Il vole un avion GTA 6"), Video(key="k", url="u", title="GTA 6")
    info = {"llm": 9.5, "polished": True, "comment_text": "Il partage un site, ce qui montre son côté servi."}
    assert "Voix" in curate.reason(clip, video, info, floor=8)
    assert curate.reason(clip, video, {**info, "comment_by": "gemini|g", "comment_rules": commentary.RULES}, floor=8) == ""
