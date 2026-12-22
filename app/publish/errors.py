"""Types d'échec d'un envoi : ce qui décide si le clip est retenté, mis en pause ou abandonné.

Avant (22/12) tout échec comptait comme un essai raté, retenté la minute suivante : une coupure internet d'une heure ou
le plafond TikTok atteint abandonnait une vingtaine de clips (3 essais en 3 minutes chacun)."""
from __future__ import annotations

import re

import httpx


class Transient(RuntimeError):
    """Panne passagère (réseau, serveur en erreur) avant que la vidéo soit créée : rien n'est parti, on réessaiera."""


class RateLimited(RuntimeError):
    """La plateforme demande d'attendre (plafond du jour, trop de requêtes). retry_after : secondes (0 = inconnu)."""

    def __init__(self, msg: str, retry_after: float = 0):
        super().__init__(msg)
        self.retry_after = retry_after


class Uncertain(RuntimeError):
    """Connexion coupée après la demande de publication : la vidéo est peut-être en ligne. Jamais renvoyée toute
    seule (deux fois la même vidéo coûte plus cher qu'une vidéo perdue)."""


_LIMIT = re.compile(r"too[ _]many[ _](posts|requests)|rate[ _-]?limit|daily[^.]{0,30}(limit|cap)|(limit|cap)[^.]{0,20}daily"
                    r"|spam_risk_too_many|at capacity|cooldown", re.I)


def is_limit(message: str) -> bool:
    return bool(_LIMIT.search(message or ""))


def is_transient(e: Exception) -> bool:
    """Vrai si l'échec vient du réseau ou d'un serveur en panne, pas du clip."""
    if isinstance(e, Uncertain):
        return False
    if isinstance(e, (Transient, httpx.TransportError, ConnectionError, TimeoutError)):
        return True
    names = {c.__name__ for c in type(e).__mro__}
    # socket.gaierror (DNS), ssl.SSLError, httplib2 (API YouTube), google-auth
    if names & {"gaierror", "SSLError", "ServerNotFoundError", "TransportError"}:
        return True
    status = getattr(getattr(e, "resp", None), "status", 0)  # googleapiclient.errors.HttpError
    return "HttpError" in names and str(status).isdigit() and int(status) >= 500
