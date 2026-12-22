"""Configuration, lue depuis les variables d'environnement (ou le fichier .env)."""
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Général
    data_dir: Path = Path("/data")
    public_url: str = "http://localhost:8000"  # URL publique (sert aux redirections OAuth)
    contact_email: str = ""  # affiché sur /privacy et /terms (exigé par Google / TikTok)
    admin_user: str = "admin"
    admin_password: str = "change-moi"
    mfa: bool = True  # code à 6 chiffres (Google Authenticator…) en plus du mot de passe
    session_days: float = 30  # durée de connexion avant de redemander mot de passe + code

    # Surveillance des sources
    poll_interval: int = 600  # secondes entre deux vérifications des chaînes

    # Transcription (faster-whisper, CPU)
    whisper_model: str = "small"  # tiny / base / small / medium
    whisper_language: str = "fr"
    whisper_threads: int = 0  # 0 = automatique

    # Vocabulaire donné à Whisper pour bien écrire les noms (GTA, villes, perso…). Vide = aucun.
    whisper_prompt: str = ("GTA 6, GTA VI, Vice City, Leonida, Lucia, Jason, GTA RP, braquage, poursuite, "
                           "flics, Twitch, stream, chat, frérot, wesh, mdr.")

    # Chat Twitch enregistré pendant les lives : ses rafales de réactions aident à trouver les moments forts
    chat_signal: bool = True
    chat_weight: float = 0.5
    chat_delay: float = 6  # secondes entre la scène et la réaction du chat

    # IA locale (Ollama) pour classer les moments et écrire les titres. Vide = désactivé.
    ollama_url: str = "http://ollama:11434"
    ollama_model: str = "qwen3.5:4b"  # 07/12 : Qwen 3.5, bien meilleur que qwen2.5 à taille égale
    # Modèle du serveur qui note les moments (et les relit) quand la tour gaming n'a pas son IA : le 3b mettait 6,4
    # presque partout (02/12 : 140 moments sur 142 sous 7). Plus lent mais bien plus juste. Vide = OLLAMA_MODEL.
    ollama_rate_model: str = "qwen3.5:9b"
    # 14/12 : 24 notations échouées en 8 h (délai dépassé). Les questions passent maintenant une par une (les
    # notes et relectures avant les scripts d'actu), le délai ne compte plus l'attente, la réponse est bornée et,
    # si le gros modèle ne répond pas, le petit (OLLAMA_MODEL) note à sa place.
    llm_rate_timeout: float = 300  # s max pour une note / relecture par le gros modèle (puis le petit essaie)
    llm_keep_alive: str = "15m"  # gros modèle gardé en mémoire entre deux notes (rechargé à chaque fois avant)
    # Notation par critères (accroche, compréhension, émotion, chute) mélangée à la note globale : moins de bruit
    # qu'une note unique d'un petit modèle. 0 = note globale seule.
    llm_rubric_mix: float = 0.5
    # Note finale d'un clip relu = moyenne des 2 lectures de l'IA (au lieu d'exiger les 2 au-dessus du minimum :
    # une seule lecture basse par hasard recalait un bon clip).
    polish_average: bool = True
    # Candidats notés par l'IA = N × clips voulus (plus de candidats = plus de chances de trouver les pépites).
    llm_pool_factor: int = 3
    llm_pool_factor_tower: int = 5  # quand la tour gaming (IA 14B rapide) répond
    # IA en ligne gratuites (API compatibles OpenAI, app/pipeline/cloud.py) : chaque question (notes, relectures,
    # découpage, titres, scripts d'actu…) part chez le premier fournisseur disponible, l'IA locale (tour, Ollama) ne
    # sert plus que de secours. Quota gratuit épuisé ou erreur : ce fournisseur est mis en pause et le suivant répond.
    # Une clé vide = fournisseur ignoré. <NOM>_MODEL impose un modèle (sinon choisi dans la liste du fournisseur).
    llm_api_order: str = ("groq,cerebras,nvidia,mistral,gemini,zai,vercel,munito,cloudflare,gonka,inferbase,"
                          "freeinference,logfare,merkium,llmkiwi,zro,kilo,routeway,requesty,anyapi,bazaarlink,"
                          "together,openrouter,cohere")
    groq_api_key: str = ""  # console.groq.com/keys
    groq_model: str = ""
    cerebras_api_key: str = ""  # cloud.cerebras.ai
    cerebras_model: str = ""
    mistral_api_key: str = ""  # console.mistral.ai (offre « Experiment » gratuite)
    mistral_model: str = ""
    gemini_api_key: str = ""  # aistudio.google.com/apikey
    gemini_model: str = ""
    openrouter_api_key: str = ""  # openrouter.ai/keys (modèles « :free »)
    openrouter_model: str = ""
    nvidia_api_key: str = ""  # build.nvidia.com (clé nvapi-…, gratuite pour le prototypage)
    nvidia_model: str = ""
    zai_api_key: str = ""  # z.ai/manage-apikey/apikey-list (modèles GLM Flash gratuits)
    zai_model: str = ""
    cloudflare_api_key: str = ""  # dash.cloudflare.com/profile/api-tokens (droit « Workers AI »)
    cloudflare_account_id: str = ""  # identifiant du compte (tableau de bord Cloudflare, colonne de droite)
    cloudflare_model: str = ""
    cohere_api_key: str = ""  # dashboard.cohere.com/api-keys (clé d'essai : 1 000 questions/mois)
    cohere_model: str = ""
    vercel_api_key: str = ""  # vercel.com → AI Gateway → API Keys (5 $ offerts/mois)
    vercel_model: str = ""
    munito_api_key: str = ""  # munito.ai (2 M jetons/jour, téléphone vérifié)
    munito_model: str = ""
    gonka_api_key: str = ""  # gonkabroker.com (1 M jetons/mois)
    gonka_model: str = ""
    inferbase_api_key: str = ""  # inferbase.ai (5 000 questions/mois)
    inferbase_model: str = ""
    freeinference_api_key: str = ""  # freeinference.org
    freeinference_model: str = ""
    logfare_api_key: str = ""  # logfare.ai (2 500 questions/jour)
    logfare_model: str = ""
    merkium_api_key: str = ""  # merkium.nl
    merkium_model: str = ""
    llmkiwi_api_key: str = ""  # llm.kiwi
    llmkiwi_model: str = ""
    zro_api_key: str = ""  # zro.moonmath.ai
    zro_model: str = ""
    kilo_api_key: str = ""  # kilo.ai
    kilo_model: str = ""
    routeway_api_key: str = ""  # routeway.ai (200 questions/jour)
    routeway_model: str = ""
    requesty_api_key: str = ""  # requesty.ai (200 questions/jour)
    requesty_model: str = ""
    anyapi_api_key: str = ""  # anyapi.ai (100 000 jetons/jour)
    anyapi_model: str = ""
    bazaarlink_api_key: str = ""  # bazaarlink.ai
    bazaarlink_model: str = ""
    together_api_key: str = ""  # together.ai (modèle gratuit Bonsai 27B)
    together_model: str = ""
    # Autre API compatible OpenAI (URL se terminant par /v1 en général), essayée après les fournisseurs connus.
    llm_api_url: str = ""
    llm_api_key: str = ""
    llm_api_model: str = ""
    llm_api_timeout: float = 90  # s max par question en ligne (puis fournisseur suivant)
    llm_api_pause: float = 600  # s de pause d'un fournisseur qui a échoué sans dire quand revenir
    llm_api_busy_pause: float = 60  # s de pause d'un fournisseur surchargé (503, 500, 408…) sans Retry-After
    llm_pool_factor_api: int = 6  # candidats notés = N × clips voulus quand l'IA en ligne répond
    # Calibrage des IA qui notent (app/pipeline/calibrate.py) : chaque IA note nos meilleurs et nos pires Shorts
    # publiés, ses notes sont décalées pour que nos meilleurs valent LLM_CALIB_TARGET. 16/12 : nos Shorts à 1 000 -
    # 28 500 vues recevaient ~4/10, le minimum de 8 était inatteignable. Une IA qui ne les distingue pas (écart des
    # médianes < LLM_CALIB_MIN_GAP) ne note plus les clips.
    llm_calib: bool = True
    llm_calib_target: float = 8
    llm_calib_min_gap: float = 0.5
    llm_calib_days: float = 7  # recalibrage chaque semaine (et à chaque changement de modèle)
    llm_calib_n: int = 12  # Shorts par groupe (meilleurs / pires)
    llm_calib_local: bool = True  # calibrer aussi l'IA du serveur (Ollama), plus lent, passe après la production
    llm_calib_tries: int = 3
    llm_calib_retry_wait: float = 20
    llm_calib_max_wait: float = 180  # IA en pause plus longtemps (quota, surcharge) : calibrage reporté d'1 h
    llm_calib_budget: float = 1500  # s max pour calibrer une IA en ligne (48 questions), sinon reporté
    llm_calib_budget_local: float = 5400  # l'IA du serveur répond en ~1 min
    # L'IA choisit le début et la fin du clip parmi les phrases autour du passage repéré (± RECUT_CONTEXT s) :
    # on garde la mise en situation et la chute au lieu d'une fenêtre calée sur le volume sonore.
    llm_recut: bool = True
    recut_context: float = 15
    min_words_to_rate: int = 12  # candidat presque muet : pas soumis à l'IA ni monté (temps d'IA gardé)
    # Signaux objectifs ajoutés à la note de l'IA (sur 10) : rafale du chat Twitch et pic de son (cris, rires).
    # Un moment où le chat explose passe le seuil même si l'IA hésite. 0 = coupé.
    chat_note_bonus: float = 1.0  # bonus max pour une rafale du chat (écart-type ≥ 4 au-dessus de l'habitude)
    spike_note_bonus: float = 0.5  # bonus max pour un pic de son (cris, rires)

    # Tour gaming (worker GPU sous Windows, dossier tower/) : elle prend la transcription (Whisper large-v3) et
    # les questions à l'IA (modèle 14B) quand elle est allumée ; éteinte, le serveur fait tout lui-même.
    gpu_token: str = ""  # jeton partagé avec la tour (vide = fonction coupée)
    gpu_offline_after: int = 60  # secondes sans nouvelles de la tour avant de la considérer éteinte
    gpu_llm: bool = True  # questions à l'IA envoyées à la tour quand elle est là
    gpu_llm_pickup: int = 90  # secondes max avant que la tour prenne une question (sinon IA du serveur)
    # VOD (pas les lives) gardées pour la tour jusqu'à N heures quand elle est éteinte (« gros calculs une fois
    # par jour »). 0 = jamais d'attente : le serveur traite tout de suite.
    gpu_wait_hours: float = 0

    # Clips
    clips_per_video: int = 3  # nombre max de clips par vidéo d'une heure (proportionnel à la durée)
    clips_max_per_video: int = 10
    # Durée calquée sur les Shorts GTA 6 de @cyprienlefute (35 à 52 s) : un Short court est regardé jusqu'au bout
    # et revu en boucle (chaque relecture compte comme une vue). La durée apprise des stats part de là.
    # Durée des Shorts : plus d'1 min exigée par TikTok pour la monétisation (Creator Rewards), même durée sur
    # YouTube (Shorts jusqu'à 3 min). Retour aux clips courts : CLIP_TARGET=45 CLIP_MIN=30 CLIP_MAX=58 dans .env
    clip_target: float = 65.0  # durée visée (s)
    clip_min: float = 61.0  # jamais sous 1 min (TikTok compte « plus d'1 min »)
    clip_max: float = 75.0  # au-delà, coupé en parties si ALLOW_PARTS, sinon le clip est limité à cette durée
    part_max: float = 90.0  # durée max d'une partie
    allow_parts: bool = False  # « partie 1/2, 2/2 » : la partie 2 n'est presque jamais vue en Shorts
    min_score: float = 0.0
    stale_chunk_hours: float = 6  # morceau de live en attente depuis plus de N h : abandonné (0 = jamais)
    # Vidéo source pas bonne = 0 clip : un moment noté sous ce score (sur 10) par l'IA n'est même pas monté
    clip_min_llm: float = 6

    # Rendu vidéo
    video_codec: str = "auto"  # auto (GPU intégré VAAPI s'il est accessible, sinon CPU), libx264 ou h264_vaapi
    vaapi_device: str = ""  # ex. /dev/dri/renderD128 pour h264_vaapi
    crf: int = 21  # qualité (plus bas = plus net et plus lourd) ; GPU : qp = crf - 1
    # Netteté des zones agrandies (facecam, jeu recadré) : 0 = rien, 0.5 = léger, 1 = fort
    sharpen: float = 0.5
    font_name: str = "Montserrat"
    hook_title: bool = True  # accroche courte en haut de la vidéo
    hook_seconds: float = 0  # durée d'affichage de l'accroche (0 = tout le clip)
    hook_emojis: bool = True  # emoji en lien avec le contenu à la fin de l'accroche
    keep_source_videos: bool = False
    # Ouverture choc : les ~2,5 s les plus fortes du clip montrées en premier, puis le clip depuis le début
    # Désactivée par défaut : les TikTok qui marchent sont un seul plan continu, sans flash ni retour en arrière
    teaser: bool = False
    teaser_seconds: float = 2.5
    # Rythme et engagement
    cut_silences: bool = True  # coupe les longs blancs de plus de SILENCE_MIN s (« jump cuts »)
    # Sur GTA l'action sans parole est le contenu : seuls les longs blancs sont coupés, et au plus
    # SILENCE_MAX_PCT % du clip (jamais sous CLIP_MIN)
    silence_min: float = 3.0
    silence_max_pct: float = 15
    # Style des TikTok qui marchent : pas d'effet ajouté (zoom, barre), la vidéo se coupe net sans carte de fin
    punch_zoom: bool = False  # zoom rapide sur la réaction au moment fort
    progress_bar: bool = False  # fine barre de progression en haut du clip
    end_question: bool = True  # question pour les commentaires dans la description YouTube
    end_card: bool = False  # question affichée à l'écran à la fin du clip
    sub_keywords: bool = False  # mots forts des sous-titres en vert (sinon blanc, mot prononcé en jaune)
    end_seconds: float = 3.5
    title_hashtags: int = 2  # hashtags ajoutés à la fin du titre YouTube (s'il reste de la place)
    tiktok_max_hashtags: int = 2  # légende courte : #gta6 #gta, comme les TikTok de la chaîne qui marchent
    # Mise en page : auto (split si une facecam est détectée, sinon classique), split, classic
    layout: str = "auto"
    split_cam_height: int = 614  # hauteur de la facecam en haut du clip (32 %, le jeu prend le reste)
    # Habillage des Shorts (app/pipeline/style.py) : « magazine » = codes relevés le 27/11 sur une chaîne FR de
    # Shorts GTA 6 à 20-400 k vues (jeu en haut, facecam en bas, titre d'ouverture 4 s, ligne de source,
    # message du chat au moment fort, crédit du streamer en fin, miniature dessinée) ; « tiktok » = ancien style
    clip_style: str = "magazine"
    mag_cam_height: int = 730  # hauteur de la facecam EN BAS en style magazine (38 %, le jeu prend le haut)
    title_seconds: float = 4.0  # durée du titre d'ouverture (style magazine)
    source_line: bool = True  # petite ligne « titre du live » (stream Untel) en haut du clip
    chat_card: bool = True  # vrai message du chat Twitch affiché au moment fort
    credit_card: bool = True  # photo + /pseudo + « SUIS-LE SUR TWITCH » à la fin du clip
    credit_seconds: float = 3.0
    short_thumbnail: bool = True  # miniature dessinée envoyée à YouTube (chaîne validée par téléphone requise)
    # 1re image du Short = miniature verticale (1/30 s) : couverture TikTok, et image de départ reprise par YouTube
    thumb_first_frame: bool = True

    # Publication
    auto_publish: bool = True
    publish_youtube: bool = True
    publish_tiktok: bool = True
    min_minutes_between_posts: int = 90
    max_posts_per_day: int = 100  # par plateforme (YouTube : 100 envois/jour), 0 = pas de limite (réglable aussi dans la page Clips)
    hashtags: str = "#shorts #clip #fr"
    # Qualité plutôt que quantité : une chaîne qui publie en rafale voit chaque Short beaucoup moins poussé.
    # écart minimum imposé entre deux envois, même si l'interface dit moins (0 = non). 30 min : reste loin des
    # rafales (BURST_MINUTES=20) et laisse la place à 16 Shorts sur les ~8 h d'envoi de la journée
    post_gap_floor: int = 30
    # Rythme auto (PACE) : le plafond de Shorts par jour monte tant que chaque Short garde ses vues (mesurées à 24 h),
    # redescend si elles baissent, et revient au plancher si elles s'effondrent (signe de spam pour YouTube)
    pace: bool = True
    pace_start: int = 8  # départ : 8 Shorts de qualité par jour ; monte à 10, 12… seulement si assez de clips passent le seuil (plafond atteint la veille) et que les vues tiennent
    pace_min: int = 8
    pace_max: int = 16
    pace_step: int = 2
    pace_step_hours: float = 48  # au plus un changement tous les N h (le temps de mesurer le nouveau rythme)
    pace_min_n: int = 8  # clips mesurés à 24 h nécessaires pour juger
    pace_keep: float = 0.85  # vues ≥ 85 % de la référence : on peut monter
    pace_drop: float = 0.75  # vues < 75 % : on redescend d'un cran
    pace_crash: float = 0.5  # vues < 50 % : retour direct au plancher
    pace_ref_days: float = 7  # référence = médiane des clips GTA des N derniers jours
    # envois max par jour et par plateforme si PACE=false (0 = aucun). Les rafales (100/jour) faisaient 0 vue
    daily_cap: int = 10
    # Mode buzz (app/boost.py) : quelques jours à fond, puis retour au normal tout seul
    boost_level: int = 20  # Shorts par jour pendant le mode buzz
    boost_min_llm: float = 7  # note IA minimum pendant le mode buzz (au lieu de PUBLISH_MIN_LLM / seuil appris)
    boost_auto_until: str = "2026-12-06 23:59"  # lance le mode buzz une fois, tout seul, jusqu'à cette date (Paris). Vide = non
    # Pas deux fois de suite le même streamer : le prochain clip vient d'un autre streamer que les N derniers
    # Shorts publiés, s'il vaut au moins DIVERSE_MIN_RATIO du meilleur (sinon le meilleur part quand même)
    diverse_last: int = 2
    diverse_min_ratio: float = 0.7
    title_memory_days: float = 7  # un titre ne doit pas ressembler à un titre des N derniers jours
    spread_posts: bool = True  # répartit les envois restants du jour sur les heures qui restent
    quiet_hours: str = "1-8"  # jamais d'envoi à ces heures (heure de Paris), même en mode GTA 6. Vide = aucune
    publish_min_llm: float = 8  # clips notés sous ce score (sur 10) par l'IA : jamais publiés automatiquement (ni en réserve)
    # Seuil strict : seuls les clips dans les N % meilleurs scores des QUALITY_DAYS derniers jours partent tout seuls
    publish_top_pct: float = 20  # 0 = pas de seuil relatif
    quality_days: float = 7
    quality_min_ref: int = 12  # clips de référence nécessaires avant d'appliquer le seuil relatif
    polish: bool = True  # avant l'envoi, l'IA relit le clip avec ce qu'elle a appris : 2e avis, titre et question revus
    polish_before_render: bool = True  # relecture faite avant le montage : un moment recalé n'est pas monté
    # Moments montés par jour (0 = tous) : les meilleurs des dernières 48 h seulement. ~15 envois par jour et par
    # plateforme : monter 350 moments par jour (22/12) remplissait le disque et faisait abandonner des lives
    render_per_day: int = 40
    polish_per_run: int = 4  # clips relus par passage du tri (toutes les 10 min)
    topic_only: bool = True  # ne publie automatiquement que les clips sur GTA (la chaîne reste dans sa niche)
    queue_max_hours: float = 36  # clip en attente depuis plus longtemps : retiré de la file (plus d'actualité)
    # Heures de publication (heure de Paris), plages séparées par des virgules. Vide = à toute heure.
    publish_hours: str = "12-14,18-22"
    timezone: str = "Europe/Paris"
    credit_streamer: bool = True  # nom + chaîne du streamer dans la description
    # Hashtags tendance ajoutés selon le titre du live et ce qui est dit dans le clip (#GTA6, #GTARP, serveur RP…)
    trend_hashtags: bool = True
    # Règles en plus : « mot1|mot2=#Tag1 #Tag2; autre=#Tag3 » (mots = expressions régulières)
    trend_rules: str = ""
    # Serveurs RP reconnus en plus de ceux connus : « Nom du serveur=#HashtagServeur; … »
    rp_servers: str = ""
    max_hashtags: int = 10

    # Anti-doublons : pas deux clips de la même scène (plusieurs streamers sur le même serveur RP)
    dedupe: bool = True
    dedupe_hours: float = 48  # comparaison avec les clips des N dernières heures
    dedupe_similarity: float = 0.3  # part de phrases en commun au-delà de laquelle c'est un doublon

    # Passages sponsorisés (pub, placement de produit, code promo) jamais clippés
    exclude_sponsored: bool = True
    sponsorblock: bool = True  # passages signalés sur SponsorBlock (vidéos YouTube)
    sponsor_pad_before: float = 20  # secondes exclues avant une phrase de pub
    sponsor_pad_after: float = 60  # et après (la pub continue souvent après « merci à … »)
    sponsor_ocr: bool = True  # lit le texte à l'écran (« sponsorisé »…) avant de garder un clip
    sponsor_ocr_every: float = 4  # une image toutes les N secondes

    # Mode « GTA 6 day one » : auto (actif à la date de sortie), on, off. Modifiable aussi dans l'interface.
    gta6_mode: str = "auto"
    gta6_date: str = "2026-11-19"
    gta6_days: int = 3  # durée du mode à partir du jour de sortie
    gta6_hours_before: float = 6  # démarre la veille au soir (lancement à minuit sur certaines plateformes)
    gta6_keywords: str = "gta 6,gta6,gta vi,gtavi,grand theft auto vi,grand theft auto 6"
    gta6_poll_interval: int = 90  # vérification des lives (s) pendant le mode
    gta6_max_recordings: int = 1  # lives enregistrés en même temps, les autres attendent leur tour
    gta6_chunk_minutes: float = 20  # live découpé en morceaux traités pendant l'enregistrement (0 = non)
    gta6_priority: str = ""  # streamers à enregistrer en premier (noms ou chaînes, séparés par des virgules)
    gta6_min_minutes_between_posts: int = 30
    gta6_publish_anytime: bool = True  # ignore les heures de publication pendant le mode
    gta6_max_posts_per_day: int = 0  # 0 = comme MAX_POSTS_PER_DAY
    # mode GTA 6 : bonus de fraîcheur dans la file (+15 % pour un clip tout neuf, moitié moins toutes les N heures).
    # Jamais plus : la note du clip doit rester ce qui décide
    gta6_fresh_bonus: float = 0.15
    gta6_fresh_hours: float = 3

    # Vidéos d'actu générées de A à Z (voir app/news) : sujet trouvé dans des flux RSS, script écrit par l'IA
    # locale, voix off locale (Piper), images libres de droits, montage vertical et sous-titres mot à mot.
    news: bool = True  # réglable aussi depuis le tableau de bord
    news_per_day: int = 3  # vidéos d'actu créées par jour (heure de Paris)
    news_interval_minutes: int = 60  # recherche d'un nouveau sujet toutes les N minutes
    news_hours: str = "7-22"  # heures de Paris où l'on cherche un sujet (vide = à toute heure)
    news_topic: str = "actualité France et monde"  # thème de la chaîne, donné à l'IA
    # Flux RSS/Atom séparés par des virgules (actu générale par défaut ; voir le README pour l'actu jeux vidéo)
    news_feeds: str = ("https://www.francetvinfo.fr/titres.rss,https://www.lemonde.fr/rss/une.xml,"
                       "https://www.20minutes.fr/feeds/rss-une.xml,"
                       "https://news.google.com/rss?hl=fr&gl=FR&ceid=FR:fr")
    news_keywords: str = ""  # seuls les articles dont le titre/résumé contient un de ces mots (vide = tous)
    news_exclude: str = ("promo,bon plan,soldes,black friday,code promo,horoscope,météo,loto,euromillions,"
                         "nécrologie,obsèques,mots croisés,podcast,vidéo :,en direct")
    news_max_age_hours: float = 24  # article plus vieux : ignoré
    news_min_score: float = 6  # note IA (sur 10) minimum du sujet pour en faire une vidéo
    news_publish: bool = True  # envoie les vidéos d'actu dans la file de publication (sinon : seulement dans Clips)
    news_target_seconds: float = 70  # durée visée de la voix off d'une actu (secondes)
    news_min_seconds: float = 60  # plus court : script rallongé, sinon sujet écarté
    news_script_steps: bool = True  # écriture en 3 étapes : faits dans l'ordre → récit libre → mise en forme
    news_writer_model: str = "qwen3.5:9b"  # modèle plus fort pour écrire le récit (vide = le modèle habituel)
    news_llm_timeout: float = 1200  # s : l'IA est partagée avec l'analyse des clips, la réponse peut attendre
    # Voix qui raconte et commente la scène sur une part des clips (essai du 22/12, voir app/pipeline/commentary.py)
    comment_share: float = 0.25  # 1 clip sur 4 ; 0 = aucun, 1 = tous
    comment_voice: str = "fr-FR-RemyMultilingualNeural"  # voix Edge (la voix Piper prend le relais si Edge ne répond pas)
    comment_speed: float = 1.1
    comment_duck: float = 0.2  # volume du live pendant que la voix parle (1 = pas baissé)
    # voix : edge (voix neuronale Microsoft gratuite, sans clé, très naturelle) ou piper (100 % locale, plus robotique)
    news_tts: str = "edge"
    news_edge_voice: str = "fr-FR-HenriNeural"  # voix d'actu (fr-FR-DeniseNeural, fr-FR-VivienneMultilingualNeural…)
    story_edge_voice: str = "fr-FR-RemyMultilingualNeural"  # voix de conteur pour les histoires
    story_edge_pitch: str = "-2Hz"  # un peu plus grave pour les histoires
    # Voix essayées par l'amélioration continue (la meilleure d'après les stats devient la voix habituelle)
    news_voices: str = "fr-FR-HenriNeural,fr-FR-RemyMultilingualNeural,fr-FR-VivienneMultilingualNeural"
    story_voices: str = "fr-FR-RemyMultilingualNeural,fr-FR-HenriNeural"
    news_expressive: bool = True  # intonation, débit et pauses qui changent selon la phrase (accroche, question…)
    news_voice_fx: bool = True  # traitement « studio » de la voix : grave nettoyé, présence, sifflantes, compression
    news_voice: str = "fr_FR-tom-medium"  # voix Piper (fr_FR-siwis-medium, fr_FR-upmc-medium, fr_FR-gilles-low…)
    news_voice_speed: float = 1.12  # débit de la voix (1 = normal) : un peu rapide, comme les comptes d'actu
    # Histoires vraies envoûtantes (voir app/news/stories.py) : faits tirés de Wikipédia, même chaîne de montage
    stories: bool = True  # réglable aussi depuis le tableau de bord
    story_per_day: int = 1  # histoires par jour (en plus des actus)
    story_target_seconds: float = 90  # durée visée de la voix off d'une histoire
    story_min_seconds: float = 75
    story_voice_speed: float = 1.0  # voix plus posée que pour l'actu
    story_topics: str = ""  # tes sujets, séparés par des virgules (aussi : fichier data/stories.txt, un par ligne)
    story_builtin: bool = True  # piocher aussi dans la liste intégrée (Room 641A, col Dyatlov, Mary Celeste…)
    news_cta: bool = True  # rappel animé « LIKE · COMMENTE · ABONNE-TOI » (vers 40 % et à la fin)
    news_brand: str = "ACTU EN BREF"  # nom de marque dans le bandeau du haut (le tien, jamais celui d'un autre compte)
    news_badge: str = "ACTU"  # pastille rouge au-dessus du titre (vide = aucune)
    news_accent: str = "#FFD400"  # couleur des cartes générées quand aucune image libre ne convient
    pexels_api_key: str = ""  # clé gratuite pexels.com/api : vidéos et photos libres de droits (recommandé)
    pixabay_api_key: str = ""  # clé gratuite sur pixabay.com/api/docs (photos + vidéos libres)
    # Images générées par IA quand les banques d'images n'ont rien de pertinent (et une sur deux pour les histoires) :
    # pollinations (gratuit, sans clé), huggingface (HF_TOKEN gratuit, FLUX.1-schnell), off
    news_ai_images: str = "pollinations"
    news_ai_gap: float = 16  # s entre deux images Pollinations (gratuit : une image toutes les ~15 s, sinon refus 402)
    news_ai_style: str = "cinematic documentary photo, dramatic lighting, highly detailed, realistic, no text"
    hf_token: str = ""
    news_openverse: bool = True  # images libres via Openverse (sans clé)
    news_wikimedia: bool = True  # images sous licence libre de Wikimedia Commons (auteur crédité en description)
    news_motion: bool = True  # habillage animé (cartes 3D, mots animés, chiffres, transitions, whoosh)
    news_map: bool = True  # survol « vu d'en haut » du lieu de l'actu en ouverture
    news_map_tiles: str = ("https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg")
    news_sfx_volume: float = 0.35  # volume des « whoosh » des transitions (0 = aucun)
    news_music_volume: float = 0.14  # volume de la musique de fond (fichiers mp3 libres de droits dans data/music)

    # Notifications (laisser vide pour désactiver)
    discord_webhook_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    notify_published: bool = True
    notify_errors: bool = True

    # Santé du serveur : alertes par notification (disque, température, mémoire, services)
    health: bool = True
    health_interval: int = 300  # secondes entre deux vérifications
    health_disk_pct: float = 90  # alerte au-delà de ce % de disque utilisé…
    health_disk_min_gb: float = 5  # … ou sous ce nombre de Go libres
    health_temp_max: float = 90  # °C (le Ryzen 4700U se protège vers 105 °C)
    health_ram_pct: float = 92
    health_repeat_hours: float = 6  # rappel tant que le problème dure (0 = une seule fois)
    health_worker_timeout: int = 600  # worker sans signe de vie depuis N secondes = planté
    health_web_url: str = "http://web:8000/healthz"  # vide = pas de vérification de l'interface

    # Découverte automatique des streamers FR qui jouent à GTA
    discover: bool = True
    discover_games: str = "Grand Theft Auto VI,Grand Theft Auto V"  # catégories Twitch
    discover_youtube: bool = True
    # recherches de lives YouTube
    discover_youtube_queries: str = "gta 6 fr,gta rp fr,gta 6 live fr,gta 5 rp fr,gta online fr"
    # Noms .env nouveaux (DISCOVER_LIMIT…) : les anciens DISCOVER_MAX_SOURCES=10 / PER_RUN=2 / MIN_VIEWERS=150
    # recopiés de .env.example sur le serveur ne bloquent plus la hausse.
    discover_min_viewers: int = Field(80, validation_alias=AliasChoices("DISCOVER_VIEWERS_MIN"))
    discover_max_sources: int = Field(30, validation_alias=AliasChoices("DISCOVER_LIMIT"))  # chaînes auto max
    discover_per_run: int = Field(4, validation_alias=AliasChoices("DISCOVER_ADD_PER_RUN"))  # ajouts par recherche
    discover_interval_minutes: int = 30  # 10 min max pendant le mode GTA 6
    discover_expire_days: int = 7  # chaîne auto retirée si plus vue en live GTA depuis N jours (0 = jamais)

    # Sauvegarde de la base et ménage du disque
    backup_keep: int = 7  # nombre de sauvegardes quotidiennes gardées (0 = pas de sauvegarde)
    source_keep_days: int = 3  # vidéos sources (échecs, lives enregistrés) supprimées après N jours
    clip_keep_days: int = 14  # fichiers des clips déjà publiés supprimés après N jours (0 = jamais)
    # fichiers des clips jamais publiés (retirés par le tri, pas postés à la main) supprimés après N jours (0 = jamais)
    unpublished_keep_days: int = 5

    youtube_client_id: str = ""
    youtube_client_secret: str = ""
    youtube_privacy: str = "public"  # public / unlisted / private
    youtube_category: str = "20"  # 20 = Gaming, 24 = Divertissement

    tiktok_client_key: str = ""
    tiktok_client_secret: str = ""
    tiktok_mode: str = "direct"  # direct (publication) ou draft (brouillon dans l'appli TikTok)
    tiktok_privacy: str = "SELF_ONLY"  # SELF_ONLY tant que l'app n'est pas auditée, puis PUBLIC_TO_EVERYONE
    tiktok_stats: bool = False  # demande aussi le scope video.list (à activer dans l'app TikTok) pour lire les vues
    # Publication TikTok sans app développeur : passe par Upload-Post (app TikTok déjà auditée, envoi public).
    # Clé : app.upload-post.com → API Keys ; profil : nom du profil où le compte TikTok est connecté.
    uploadpost_api_key: str = ""
    uploadpost_user: str = ""
    uploadpost_privacy: str = "PUBLIC_TO_EVERYONE"  # ou SELF_ONLY pour un essai privé
    # Ou via Zernio (zernio.com, app TikTok auditée) : prioritaire sur Upload-Post si la clé est remplie.
    # ZERNIO_ACCOUNT_ID vide = 1er compte TikTok connecté au compte Zernio.
    zernio_api_key: str = ""
    zernio_account_id: str = ""
    zernio_privacy: str = "PUBLIC_TO_EVERYONE"  # ou SELF_ONLY pour un essai privé

    # Apprentissage : relevé des stats des clips publiés et ajustement automatique du montage
    learning: bool = True
    stats_interval_hours: float = 3
    stats_days: int = 30  # suivi des publications pendant N jours
    learn_min_clips: int = 10  # nombre de clips mesurés avant de modifier quoi que ce soit
    learn_age_hours: float = 72  # âge auquel on compare les clips entre eux
    review_age_hours: float = 24  # chaque Short est analysé (et signalé) une fois cet âge atteint
    # Apprentissage « flops vs succès » (05/12) : les Shorts d'avant cette date (chaîne neuve, ~10 vues chacun)
    # faussaient tout ; la rétention d'un Short à quelques vues ne veut rien dire ; l'objectif est en vues absolues
    learn_since: str = "2026-11-23"
    learn_ret_min_views: int = 50  # rétention / interactions comptées seulement à partir de N vues
    view_goal: int = 10000  # vues visées par Short (nos meilleurs en font ~1 000-3 500 : tout reste à gagner)
    top_min_views: int = 300  # un « meilleur clip » montré en exemple à l'IA a au moins N vues
    burst_minutes: float = 20  # Short publié moins de N min après le précédent : « rafale », écarté de l'apprentissage
    explore: float = 0.15  # part des clips qui testent l'autre choix appris (teaser)
    # variation aléatoire de la durée visée (±15 %, toujours bornée par CLIP_MIN / CLIP_MAX) pour mesurer ce qui marche
    duration_explore: float = 0.15
    # Amélioration continue : une part des vidéos essaie une autre version d'UN réglage de montage (voix, débit,
    # zoom, sous-titres…) ; la version qui fait les meilleures stats devient la version par défaut
    experiments: bool = True
    experiment_rate: float = 0.25  # part des vidéos qui essaient une autre version
    clip_title_style: str = "action"  # action (« Streamer fait X GTA 6 ») ou citation (« Streamer : « phrase » 😭 »)
    title_test_share: float = 0.5  # part des clips qui testent l'autre style de titre tant qu'il n'est pas tranché
    experiment_min: int = 4  # vidéos mesurées par version avant de pouvoir la déclarer meilleure
    sub_pop: bool = True  # sous-titres qui apparaissent avec un petit effet de rebond
    # Accroche des 2 premières secondes des Shorts : texte choc (titre), début sur le pic (cold open), zoom d'entrée
    # ou question à l'écran ; variée par clip puis la meilleure (rétention + vues) est favorisée
    opening_test: bool = True
    opening_default: str = "titre"
    opening_min: int = 5  # Shorts mesurés par ouverture avant de pouvoir la déclarer meilleure
    opening_explore: float = 0.2  # une fois tranché : part des Shorts qui continuent d'essayer les autres
    opening_zoom_seconds: float = 1.8

    # Croissance de la chaîne (app/growth.py) : on double ce qui marche, on coupe ce qui ne marche pas
    subscribe_link: bool = True  # lien « abonne-toi » en un clic dans les descriptions YouTube
    growth_mix: bool = True  # le format qui fait le plus de vues passe devant, et est produit plus souvent
    mix_days: float = 7  # Shorts des N derniers jours comparés par format (clips GTA, actus, histoires)
    mix_min: int = 4  # Shorts mesurés par format avant de changer quoi que ce soit
    mix_test_days: float = 3  # format qui ne marche pas : plus produit qu'une fois tous les N jours (pour retester)
    news_max_per_day: int = 5  # au plus, quand les actus marchent mieux que le reste
    story_max_per_day: int = 4
    # Réserve : un clip GTA juste sous le seuil appris (note IA, top %) n'est plus jeté ; il part quand la file
    # serait vide (le 27/11 : 87 % des clips retirés, plus un seul clip GTA en file, des créneaux perdus)
    reserve: bool = True
    reserve_max: int = 20  # clips gardés en réserve au plus, par plateforme (les mieux notés)
    # Les streamers dont les clips marchent le mieux sont enregistrés et traités en premier
    source_priority: bool = True
    # appel à l'écran en fin de clip, testé par l'amélioration continue et jugé sur les abonnés gagnés pour 1000 vues
    # (3/12 : ~0,4 abonné/jour pour ~5000 vues/jour : on le met par défaut, « LA SUITE DEMAIN : ABONNE-TOI »)
    clip_cta: bool = True
    # rappel « LIKE + ABONNE-TOI » (2 pastilles) vers le milieu des Shorts YouTube et TikTok (style magazine),
    # testé par l'amélioration continue (essai « rappel ») et jugé sur les abonnés gagnés pour 1000 vues
    clip_like_sub: bool = True
    like_sub_seconds: float = 2.5
    like_sub_at: float = 0.45  # position dans le clip (0-1)
    tiktok_cta_line: bool = True  # « ❤️ Like + abonne-toi pour la suite » dans la légende TikTok
    # Estimation des revenus une fois monétisée (€ pour 1000 vues, part du créateur, chaîne FR ; fourchette ×0,5-×2)
    rpm_shorts: float = 0.04  # Shorts : quelques centimes pour 1000 vues
    rpm_long: float = 1.5  # vidéos longues (compilations) gaming FR
    rpm_tiktok: float = 0.4  # TikTok Creator Rewards : € pour 1000 vues qualifiées (vidéos de plus d'1 min)
    # Interactions (app/interact.py) : 0 commentaire sur les 189 premiers Shorts (27/11)
    first_comment: bool = True  # la chaîne pose la question du clip en 1er commentaire (reconnexion YouTube requise)
    first_comment_delay: float = 3  # minutes après l'envoi (le temps que YouTube enregistre la vidéo)
    comment_replies: bool = True  # la chaîne répond aux commentaires des spectateurs (IA locale)
    reply_per_run: int = 4
    reply_per_day: int = 40  # 50 unités de quota YouTube par réponse
    playlists: bool = True  # chaque vidéo rangée dans une playlist par streamer (« Squeezie GTA 6 : … »)
    community_every: float = 15  # minutes entre deux tours (réponses, playlists)
    share_line: bool = True  # « 📤 Envoie-le à un pote… » dans les descriptions YouTube
    # Série par streamer : « 📺 Série Squeezie GTA 6 · épisode 12 » (description) et appel à s'abonner pour
    # l'épisode suivant sous la question du 1er commentaire (YouTube ne permet pas d'épingler par l'API)
    series: bool = True
    comment_sub_line: bool = True
    # Compilations longues hebdomadaires (app/compile.py) : les seules vidéos qui font des heures de visionnage
    compil: bool = True  # réglable aussi depuis la page Statistiques
    compil_kinds: str = "clip"  # clip (meilleurs moments GTA), story (histoires), news, séparés par des virgules
    # Version 16:9 plein écran de chaque clip (comme dans le live), gardée à côté du Short : la vidéo de la semaine
    # est montée avec elle plutôt qu'avec le Short vertical posé au milieu (« à refaire complètement », 29/11)
    wide_master: bool = True
    wide_subtitles: bool = True  # sous-titres en bas de la version 16:9
    compil_wide_only: bool = True  # que des moments en plein écran 16:9 (version large rendue avec le Short, ou vidéo source encore là)
    compil_captions: bool = True  # légende courte écrite par l'IA locale pour chaque moment (au lieu du titre brut du Short)
    compil_moment_max: float = 50  # secondes au plus par moment (le passage autour du moment fort), 0 = tout le moment
    compil_gta_only: bool = True  # que des moments GTA (ni actus, ni histoires, ni autre jeu), COMPIL_KINDS ignoré
    compil_per_week: int = 2  # « vidéo de la semaine » 1 ou 2 fois par semaine (réglable sur la page Statistiques)
    compil_day: int = 6  # jour de publication (0 = lundi … 6 = dimanche)
    compil_day2: int = 2  # 2e jour quand il y en a 2 par semaine (2 = mercredi)
    compil_hour: int = 15  # heure de Paris à partir de laquelle la compilation est montée (~15-30 min)
    compil_publish_hour: int = 18  # heure de mise en ligne (le soir : meilleures heures de la chaîne)
    compil_days: float = 7  # meilleurs Shorts des N derniers jours (jamais deux fois le même)
    compil_max: int = 20  # Shorts au plus dans une compilation (~45 s chacun : 8 min et plus = pubs au milieu)
    compil_target_seconds: float = 660  # durée visée (~11 min : assez pour les pubs au milieu, sans remplissage)
    compil_per_streamer: int = 3  # moments d'un même streamer au plus (variété), levé s'il n'y a pas assez
    compil_min: int = 6  # en dessous, pas de compilation cette semaine
    compil_min_seconds: float = 300  # 5 min au moins (sous 3 min, YouTube la prendrait pour un Short)
    compil_intro: bool = True  # ouverture : 3 flashs des meilleurs moments puis carte titre animée
    compil_outro: bool = True  # carte de fin (préféré en commentaire, abonnement, prochain TOP, merci aux streamers)
    compil_bumpers: bool = True  # carte « #7 » animée avant chaque moment
    compil_voice: bool = True  # voix off (Edge, voix locale Piper en secours) : intro, numéros, podium, fin
    compil_edge_voice: str = ""  # voix Edge de la voix off (vide = NEWS_EDGE_VOICE)
    compil_music: bool = True  # musique (data/music) sous l'ouverture et la fin
    compil_loudnorm: bool = True  # son mis au même niveau d'un moment à l'autre (-14 LUFS, norme YouTube)
    compil_category: str = "20"  # 20 = Gaming (histoires : 24 = Divertissement)

    # --- Durée par plateforme (18/12) ---
    platform_cuts: bool = True  # 2 versions par moment : YouTube court (vues ×3-5 sous 45 s) et TikTok > 1 min (Creator Rewards)
    yt_clip_min: float = 30.0
    yt_clip_target: float = 40.0
    yt_clip_max: float = 45.0
    # --- Volume TikTok (18/12) ---
    tiktok_daily_max: int = 15  # TikTok/jour au plus, indépendant du rythme auto YouTube (limite Zernio 15/24 h ; 0 = rythme auto)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "clip.db"

    @property
    def videos_dir(self) -> Path:
        return self.data_dir / "videos"

    @property
    def backups_dir(self) -> Path:
        return self.data_dir / "backups"

    @property
    def clips_dir(self) -> Path:
        return self.data_dir / "clips"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    for d in (s.data_dir, s.videos_dir, s.clips_dir):
        d.mkdir(parents=True, exist_ok=True)
    return s
