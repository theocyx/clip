"""Publication TikTok via la Content Posting API (v2), ou via Zernio / Upload-Post quand l'app développeur
n'est pas validée (ZERNIO_API_KEY ou UPLOADPOST_API_KEY : leur app TikTok auditée publie en public,
sans automatiser de navigateur). Zernio est prioritaire si sa clé est remplie."""
from __future__ import annotations

import os
import time
import urllib.parse
import uuid

import httpx

from ..config import get_settings
from . import creds
from .errors import RateLimited, Transient, Uncertain, is_limit

API = "https://open.tiktokapis.com/v2"
SCOPES = "user.info.basic,video.publish,video.upload"
MB = 1024 * 1024


def redirect_uri() -> str:
    return get_settings().public_url.rstrip("/") + "/auth/tiktok/callback"


UPLOADPOST = "https://api.upload-post.com/api"


def via_uploadpost() -> bool:
    s = get_settings()
    return bool(s.uploadpost_api_key and s.uploadpost_user) and not via_zernio()


ZERNIO = "https://zernio.com/api/v1"


def via_zernio() -> bool:
    return bool(get_settings().zernio_api_key)


def via_service() -> bool:
    return via_zernio() or via_uploadpost()


def configured() -> bool:
    s = get_settings()
    return via_service() or bool(s.tiktok_client_key and s.tiktok_client_secret)


def connected() -> bool:
    return via_service() or (configured() and creds.load("tiktok") is not None)


def _zernio_headers() -> dict:
    return {"Authorization": f"Bearer {get_settings().zernio_api_key}"}


def zernio_account(http: httpx.Client | None = None) -> dict:
    """Compte TikTok Zernio utilisé (ZERNIO_ACCOUNT_ID, sinon le 1er compte TikTok actif)."""
    own = http is None
    http = http or httpx.Client(timeout=30)
    try:
        r = http.get(f"{ZERNIO}/accounts", headers=_zernio_headers())
        if r.status_code >= 400:
            raise _refused(r, "Zernio")
        accounts = [a for a in r.json().get("accounts") or [] if a.get("platform") == "tiktok"]
    finally:
        if own:
            http.close()
    want = get_settings().zernio_account_id
    for a in accounts:
        if (want and a.get("_id") == want) or (not want and a.get("isActive", True)):
            return a
    raise RuntimeError("Zernio : aucun compte TikTok connecté" + (f" avec l'id {want}" if want else ""))


def _zernio_tiktok(post: dict) -> dict:
    return next((p for p in post.get("platforms") or [] if p.get("platform") == "tiktok"), {})


def _refused(r: httpx.Response, what: str, data: dict | None = None) -> Exception:
    """Erreur adaptée à une réponse HTTP refusée : plafond / trop de requêtes, panne du service, ou vrai refus."""
    data = data or {}
    msg = f"{what} : HTTP {r.status_code} {str(data.get('error') or data.get('message') or r.text)[:300]}"
    if r.status_code == 429:
        wait = str((getattr(r, "headers", None) or {}).get("retry-after") or "")
        details = data.get("details") if isinstance(data.get("details"), dict) else {}
        wait = wait if wait.isdigit() else str(details.get("retryAfterSeconds") or "")
        return RateLimited(msg, float(wait) if wait.isdigit() else 0)
    return Transient(msg) if r.status_code >= 500 else RuntimeError(msg)


def zernio_state(pid: str) -> str:
    """État TikTok d'un post Zernio ("published", "failed", "publishing"…), "" si inconnu."""
    with httpx.Client(timeout=30) as http:
        r = http.get(f"{ZERNIO}/posts/{pid}", headers=_zernio_headers())
    if r.status_code >= 400:
        return ""
    post = r.json().get("post") or {}
    return _zernio_tiktok(post).get("status") or post.get("status") or ""


def _zernio_create(http, body: dict, key: str) -> dict:
    """Crée le post (POST /posts) et renvoie la réponse. key : identifie l'envoi chez Zernio pendant 24 h : la même
    demande refaite après une coupure ou un redémarrage renvoie le post d'origine au lieu d'en publier un 2e."""
    for n in range(4):
        headers = _zernio_headers()
        if key:
            headers["Idempotency-Key"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{key}#{n}"))
        r = http.post(f"{ZERNIO}/posts", headers=headers, json=body, timeout=900)
        try:
            data = r.json()
        except ValueError:
            data = {}
        details = data.get("details") if isinstance(data.get("details"), dict) else {}
        if r.status_code == 409:
            if details.get("existingPostId"):  # déjà publié ou en cours : on suit ce post-là
                return {"post": {"_id": details["existingPostId"]}}
            raise Transient(f"Zernio : envoi précédent encore en cours ({str(data.get('error') or r.text)[:200]})")
        post = data.get("post") or {}
        if r.status_code >= 400 and not post:
            raise _refused(r, "Zernio", data)
        replayed = r.status_code == 200 and "idempotent" in str(data.get("message") or "").lower()
        status = _zernio_tiktok(post).get("status") or post.get("status")
        if not (replayed and status in ("failed", "cancelled")):
            break  # sinon : l'essai précédent a échoué pour de bon, il faut une nouvelle clé pour réessayer
    return data


def _zernio(path: str, title: str, cover_ms: int, wait: float = 10, tries: int = 90, on_created=None,
            key: str = "") -> str:
    """Envoi direct (URL présignée) puis publication immédiate, suivi jusqu'à ~15 min.
    Renvoie l'identifiant du post Zernio (sert ensuite à relever les stats). on_created(id) : appelé dès que le post
    existe, avant le suivi (un redémarrage pendant le suivi ne doit pas renvoyer la vidéo)."""
    s = get_settings()
    headers = _zernio_headers()
    with httpx.Client(timeout=120) as http:
        account = s.zernio_account_id or zernio_account(http)["_id"]
        r = http.post(f"{ZERNIO}/media/presign", headers=headers,
                      json={"filename": os.path.basename(path), "contentType": "video/mp4",
                            "size": os.path.getsize(path)})
        if r.status_code >= 400:
            raise _refused(r, "Zernio envoi")
        media = r.json()
        with open(path, "rb") as f:
            up = http.put(media["uploadUrl"], content=f.read(), headers={"Content-Type": "video/mp4"}, timeout=900)
        if up.status_code >= 300:
            raise _refused(up, "Zernio envoi du fichier")
        body = {"content": title[:2200], "mediaItems": [{"type": "video", "url": media["publicUrl"]}],
                "platforms": [{"platform": "tiktok", "accountId": account}], "publishNow": True,
                "tiktokSettings": {"privacyLevel": s.zernio_privacy, "allowComment": True, "allowDuet": True,
                                   "allowStitch": True, "contentPreviewConfirmed": True,
                                   "expressConsentGiven": True, "videoCoverTimestampMs": max(0, int(cover_ms))}}
        data = _zernio_create(http, body, key)
        post = data.get("post") or {}
        pid = post.get("_id")
        if pid and on_created:
            on_created(str(pid))
        for i in range(tries + 1):
            tk = _zernio_tiktok(post)
            status = tk.get("status") or post.get("status")
            if status == "published":
                # l'id Zernio : le platformPostId donné à la publication (« v_pub_url~v2.… ») n'est pas l'id
                # définitif de la vidéo, et les stats Zernio ne le reconnaissent pas
                return str(pid or tk.get("platformPostId"))
            if status in ("failed", "cancelled"):
                err = str(tk.get("errorMessage") or data.get("error") or status)
                raise (RateLimited if is_limit(err) else RuntimeError)(f"Zernio TikTok : {err}")
            if not pid or i == tries:
                break
            time.sleep(wait)
            try:
                g = http.get(f"{ZERNIO}/posts/{pid}", headers=headers)
                data = g.json() if g.status_code < 400 else {}
            except (httpx.TransportError, ValueError):  # suivi coupé : le post existe, on continue de le suivre
                data = {}
            post = data.get("post") or post
    return str(pid or "zernio")


def _uploadpost(path: str, title: str, cover_ms: int, wait: float = 10, tries: int = 90, on_created=None) -> str:
    """Envoi asynchrone puis suivi de l'état (jusqu'à ~15 min). Renvoie l'identifiant de la vidéo TikTok."""
    s = get_settings()
    headers = {"Authorization": f"Apikey {s.uploadpost_api_key}"}
    data = {"user": s.uploadpost_user, "platform[]": "tiktok", "title": title[:2200],
            "privacy_level": s.uploadpost_privacy, "cover_timestamp": str(max(0, int(cover_ms))),
            "async_upload": "true"}
    with httpx.Client(timeout=120) as http:
        with open(path, "rb") as f:
            try:
                r = http.post(f"{UPLOADPOST}/upload", headers=headers, data=data,
                              files={"video": (os.path.basename(path), f, "video/mp4")}, timeout=900)
            except (httpx.ReadError, httpx.ReadTimeout, httpx.RemoteProtocolError) as e:  # reçue, réponse perdue
                raise Uncertain(f"Upload-Post : connexion coupée pendant la publication ({type(e).__name__}), "
                                "vérifie sur TikTok si la vidéo est en ligne avant de la renvoyer") from e
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code >= 400 or body.get("success") is False:
            raise _refused(r, "Upload-Post", body)
        rid = body.get("request_id")
        if not rid:
            return str(body.get("post_id") or "uploadpost")
        if on_created:
            on_created(str(rid))
        for _ in range(tries):
            time.sleep(wait)
            try:
                st = http.get(f"{UPLOADPOST}/uploadposts/status", headers=headers, params={"request_id": rid}).json()
            except (httpx.TransportError, ValueError):
                continue
            res = next((x for x in st.get("results") or [] if x.get("platform") == "tiktok"), {})
            if st.get("status") == "completed" or res.get("status") == "completed" or res.get("success") is True:
                return str(res.get("platform_post_id") or body.get("post_id") or rid)
            if st.get("status") in ("failed", "not_found") or res.get("status") in ("failed", "skipped"):
                raise RuntimeError(f"Upload-Post TikTok : {res.get('message') or st.get('message') or st.get('status')}")
    return str(rid)


def scopes() -> str:
    return SCOPES + (",video.list" if get_settings().tiktok_stats else "")


def auth_url(state: str) -> str:
    q = {"client_key": get_settings().tiktok_client_key, "scope": scopes(), "response_type": "code",
         "redirect_uri": redirect_uri(), "state": state}
    return "https://www.tiktok.com/v2/auth/authorize/?" + urllib.parse.urlencode(q)


def _token_request(data: dict) -> dict:
    s = get_settings()
    r = httpx.post(f"{API}/oauth/token/", data={"client_key": s.tiktok_client_key,
                                                "client_secret": s.tiktok_client_secret, **data},
                   headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=30)
    tok = r.json()
    if "access_token" not in tok:
        raise RuntimeError(f"TikTok OAuth : {tok}")
    tok["expires_at"] = time.time() + int(tok.get("expires_in", 86400)) - 120
    return tok


def finish_auth(code: str) -> None:
    tok = _token_request({"code": code, "grant_type": "authorization_code", "redirect_uri": redirect_uri()})
    name = ""
    try:
        r = httpx.get(f"{API}/user/info/", params={"fields": "display_name"},
                      headers={"Authorization": f"Bearer {tok['access_token']}"}, timeout=30)
        name = r.json()["data"]["user"]["display_name"]
    except Exception:
        pass
    creds.save("tiktok", tok, account=name)


def _access_token() -> str:
    tok = creds.load("tiktok")
    if not tok:
        raise RuntimeError("Compte TikTok non connecté")
    if time.time() >= tok.get("expires_at", 0):
        tok = _token_request({"grant_type": "refresh_token", "refresh_token": tok["refresh_token"]})
        creds.save("tiktok", tok)
    return tok["access_token"]


def chunk_plan(size: int) -> tuple[int, int]:
    """(taille de morceau, nombre de morceaux) selon les règles TikTok (5-64 Mo, dernier ≤ 128 Mo)."""
    if size <= 64 * MB:
        return size, 1
    chunk = 10 * MB
    return chunk, size // chunk


def _check(r: httpx.Response) -> dict:
    data = r.json()
    err = data.get("error", {})
    if err.get("code") not in (None, "ok"):
        msg = f"TikTok : {err.get('code')} – {err.get('message')}"
        raise (RateLimited if is_limit(msg) else RuntimeError)(msg)
    return data.get("data", {})


def upload(path: str, title: str, cover_ms: int = 1000, on_created=None, key: str = "") -> str:
    """cover_ms : image de couverture (0 = 1re image, la miniature dessinée en style magazine).
    on_created(id) : appelé dès que la publication existe, avant d'attendre qu'elle soit en ligne.
    key : identifiant stable de l'envoi, contre les doublons (Zernio)."""
    if via_zernio():
        return _zernio(path, title, cover_ms, on_created=on_created, key=key)
    if via_uploadpost():
        return _uploadpost(path, title, cover_ms, on_created=on_created)
    s = get_settings()
    headers = {"Authorization": f"Bearer {_access_token()}", "Content-Type": "application/json; charset=UTF-8"}
    size = os.path.getsize(path)
    chunk, count = chunk_plan(size)
    source = {"source": "FILE_UPLOAD", "video_size": size, "chunk_size": chunk, "total_chunk_count": count}

    with httpx.Client(timeout=120) as http:
        if s.tiktok_mode == "draft":
            init = _check(http.post(f"{API}/post/publish/inbox/video/init/", headers=headers, json={"source_info": source}))
        else:
            info = _check(http.post(f"{API}/post/publish/creator_info/query/", headers=headers))
            options = info.get("privacy_level_options") or ["SELF_ONLY"]
            privacy = s.tiktok_privacy if s.tiktok_privacy in options else "SELF_ONLY"
            body = {"post_info": {"title": title[:2200], "privacy_level": privacy, "disable_duet": False,
                                  "disable_comment": False, "disable_stitch": False, "video_cover_timestamp_ms": max(0, int(cover_ms))},
                    "source_info": source}
            init = _check(http.post(f"{API}/post/publish/video/init/", headers=headers, json=body))
        publish_id, upload_url = init["publish_id"], init["upload_url"]

        with open(path, "rb") as f:
            for i in range(count):
                start = i * chunk
                length = size - start if i == count - 1 else chunk
                f.seek(start)
                data = f.read(length)
                r = http.put(upload_url, content=data, headers={
                    "Content-Type": "video/mp4", "Content-Length": str(length),
                    "Content-Range": f"bytes {start}-{start + length - 1}/{size}"}, timeout=600)
                if r.status_code not in (200, 201, 206):
                    raise RuntimeError(f"TikTok envoi morceau {i}: HTTP {r.status_code} {r.text[:200]}")
        if on_created:
            on_created(str(publish_id))

        for _ in range(60):  # jusqu'à ~10 min
            time.sleep(10)
            st = _check(http.post(f"{API}/post/publish/status/fetch/", headers=headers, json={"publish_id": publish_id}))
            status = st.get("status")
            if status in ("PUBLISH_COMPLETE", "SEND_TO_USER_INBOX"):
                ids = st.get("publicaly_available_post_id") or st.get("publicly_available_post_id") or []
                return str(ids[0]) if ids else publish_id
            if status == "FAILED":
                raise RuntimeError(f"TikTok : échec ({st.get('fail_reason')})")
    return publish_id


def _num(x) -> int:
    try:
        return int(x or 0)
    except (TypeError, ValueError):
        return 0


def _zernio_metrics(a: dict) -> dict:
    return {"views": _num(a.get("views") or a.get("impressions")), "likes": _num(a.get("likes")),
            "comments": _num(a.get("comments")), "shares": _num(a.get("shares"))}


# Zernio refuse une plage de plus de 89 jours : toDate - fromDate ≤ 88 jours
ZERNIO_MAX_DAYS = 88


def zernio_stats(ids: list[str], days: int = 60, pages: int = 10) -> dict[str, dict]:
    """Vues, likes, commentaires, partages des vidéos TikTok publiées par Zernio (GET /analytics, une liste par
    page plutôt qu'un appel par vidéo). `ids` : identifiants TikTok ou Zernio enregistrés à l'envoi."""
    from datetime import date, timedelta

    want, out = set(ids), {}
    if not want:
        return out
    params = {"platform": "tiktok", "limit": 100,
              "fromDate": (date.today() - timedelta(days=min(ZERNIO_MAX_DAYS, days))).isoformat(),
              "toDate": date.today().isoformat()}
    if get_settings().zernio_account_id:
        params["accountId"] = get_settings().zernio_account_id
    with httpx.Client(timeout=60) as http:
        for page in range(1, pages + 1):
            r = http.get(f"{ZERNIO}/analytics", headers=_zernio_headers(), params={**params, "page": page})
            if r.status_code == 402:
                raise RuntimeError("Zernio : l'option Analytics n'est pas incluse dans l'abonnement")
            if r.status_code >= 400:
                raise RuntimeError(f"Zernio stats : HTTP {r.status_code} {r.text[:200]}")
            data = r.json()
            if data.get("hasAnalyticsAccess") is False:
                raise RuntimeError("Zernio : l'option Analytics n'est pas incluse dans l'abonnement")
            items = data.get("posts") or []
            for it in items:
                plats = [x for x in it.get("platformAnalytics") or [] if x.get("platform", "tiktok") == "tiktok"]
                keys = {str(k) for k in (it.get("postId"), it.get("latePostId"), it.get("_id")) if k}
                keys |= {str(x["platformPostId"]) for x in plats if x.get("platformPostId")}
                metrics = (plats[0].get("analytics") if plats else None) or it.get("analytics") or {}
                for k in keys & want:
                    out[k] = _zernio_metrics(metrics)
            pg = data.get("pagination") or {}
            if not items or page >= _num(pg.get("pages") or pg.get("totalPages") or page) or want <= set(out):
                break
    return out


def _zernio_when(it: dict):
    from datetime import datetime, timezone
    plats = [x for x in it.get("platformAnalytics") or it.get("platforms") or [] if x.get("platform", "tiktok") == "tiktok"]
    for raw in [it.get("publishedAt")] + [x.get("publishedAt") for x in plats] + [it.get("scheduledFor"), it.get("createdAt")]:
        if raw:
            try:
                dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            except ValueError:
                continue
            return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).replace(tzinfo=None)
    return None


def zernio_posts(days: int = 60, pages: int = 10) -> list[tuple[str, object]]:
    """[(id Zernio, date de publication UTC naïve)] des vidéos TikTok publiées par Zernio."""
    from datetime import date, timedelta

    params = {"platform": "tiktok", "limit": 100,
              "fromDate": (date.today() - timedelta(days=min(ZERNIO_MAX_DAYS, days))).isoformat(),
              "toDate": date.today().isoformat()}
    if get_settings().zernio_account_id:
        params["accountId"] = get_settings().zernio_account_id
    out = []
    with httpx.Client(timeout=60) as http:
        for page in range(1, pages + 1):
            r = http.get(f"{ZERNIO}/analytics", headers=_zernio_headers(), params={**params, "page": page})
            if r.status_code >= 400:
                raise RuntimeError(f"Zernio liste des posts : HTTP {r.status_code} {r.text[:200]}")
            data = r.json()
            items = data.get("posts") or []
            for it in items:
                zid = it.get("latePostId") or it.get("_id")
                when = _zernio_when(it)
                if zid and when:
                    out.append((str(zid), when))
            pg = data.get("pagination") or {}
            if not items or page >= _num(pg.get("pages") or pg.get("totalPages") or page):
                break
    return out


def zernio_insights(days: int = ZERNIO_MAX_DAYS) -> dict:
    """Abonnés et vues du compte TikTok jour par jour (Zernio, GET /analytics/tiktok/account-insights).
    Renvoie {"days": {date: {"subs", "views"}}, "missing": [messages]} ; TikTok a 1 à 2 jours de retard."""
    from datetime import date, timedelta

    with httpx.Client(timeout=60) as http:
        account = get_settings().zernio_account_id or zernio_account(http)["_id"]
        r = http.get(f"{ZERNIO}/analytics/tiktok/account-insights", headers=_zernio_headers(), params={
            "accountId": account, "metrics": "follower_count,video_views,likes", "metricType": "time_series",
            "fromDate": (date.today() - timedelta(days=min(ZERNIO_MAX_DAYS, days))).isoformat(), "toDate": date.today().isoformat()})
    if r.status_code == 402:
        raise RuntimeError("Zernio : l'option Analytics n'est pas incluse dans l'abonnement")
    if r.status_code == 412:
        raise RuntimeError("Zernio : autorisation TikTok « statistiques » manquante, reconnecte TikTok dans Zernio")
    if r.status_code >= 400:
        raise RuntimeError(f"Zernio stats du compte : HTTP {r.status_code} {r.text[:200]}")
    data = r.json()
    out: dict[str, dict] = {}
    for metric, field in (("follower_count", "subs"), ("video_views", "views")):
        for v in ((data.get("metrics") or {}).get(metric) or {}).get("values") or []:
            if v.get("date") and v.get("value") is not None:
                out.setdefault(str(v["date"])[:10], {})[field] = _num(v["value"])
    missing = [m.get("message") or m.get("metric") for m in data.get("unavailableMetrics") or []]
    return {"days": out, "missing": [m for m in missing if m]}


def stats(video_ids: list[str]) -> dict[str, dict]:
    """Vues, likes, commentaires, partages : via Zernio si sa clé est remplie, sinon l'API TikTok (scope
    video.list, seuls les vrais identifiants de vidéo comptent)."""
    if via_zernio():
        return zernio_stats([v for v in video_ids if v and v != "zernio"])
    ids = [v for v in video_ids if v.isdigit()]
    if not ids or not get_settings().tiktok_stats or via_service():
        return {}
    headers = {"Authorization": f"Bearer {_access_token()}", "Content-Type": "application/json; charset=UTF-8"}
    out: dict[str, dict] = {}
    with httpx.Client(timeout=60) as http:
        for i in range(0, len(ids), 20):
            data = _check(http.post(f"{API}/video/query/", headers=headers,
                                    params={"fields": "id,view_count,like_count,comment_count,share_count"},
                                    json={"filters": {"video_ids": ids[i:i + 20]}}))
            for v in data.get("videos", []):
                out[str(v["id"])] = {"views": int(v.get("view_count", 0)), "likes": int(v.get("like_count", 0)),
                                     "comments": int(v.get("comment_count", 0)), "shares": int(v.get("share_count", 0))}
    return out
