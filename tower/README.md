# Tour gaming : les gros calculs sur ta carte graphique

Le serveur garde tout le reste (lives, file, publication). Quand ta tour Windows est allumée, elle prend :

| Calcul | Sur le serveur | Sur la tour (RX 6700 XT, 12 Go) |
|---|---|---|
| Transcription | Whisper small, processeur | **Whisper large-v3**, carte graphique (Vulkan) |
| IA (notes, titres, accroches, scripts d'actu) | qwen3.5:4b (notes : qwen3.5:9b) | **qwen3.5:9b** |

Tour éteinte, en veille ou plantée : le serveur s'en rend compte en une minute et termine lui-même, à partir de là
où la tour s'était arrêtée. Les clips GTA 6 ne sont jamais bloqués.

## 1. Sur le serveur (une fois)

```bash
cd ~/clip && echo "GPU_TOKEN=$(openssl rand -hex 24)" >> .env && grep GPU_TOKEN .env
docker compose up -d
```

Garde le jeton affiché pour l'étape suivante.

## 2. Sur la tour Windows (une fois)

Ta tour doit être connectée à Tailscale (même compte que le serveur). Ouvre **PowerShell** (pas besoin d'être
administrateur) et colle :

```powershell
irm https://debian13.tail5aaaeb.ts.net/tower/install.ps1 | iex
```

Il demande le jeton puis installe tout (Python, FFmpeg, Ollama, Whisper sur la carte graphique, les modèles :
environ 11 Go, 15 à 40 min selon ta connexion). S'il n'existe pas de version de Whisper toute prête pour les cartes
AMD, il la compile lui-même (une seule fois, 10 à 20 min de plus). À la fin, une vérification affiche la carte
graphique utilisée.

La tour démarre ensuite toute seule à chaque ouverture de session, en fond, sans fenêtre. L'état est affiché sur le
tableau de bord du site (🎮 Tour gaming).

L'IA de la tour (Ollama, qwen3.5:9b) se règle sur le tableau de bord : 🎮 Tour gaming → IA de la tour
**Activer / Désactiver** (désactivée par défaut). Désactivée, la tour arrête Ollama (et llama-server) dans la minute
et ne le relance jamais ; c'est l'IA du serveur (qwen3.5:9b) qui répond. Activée, la tour lance Ollama elle-même.

Essai possible d'un modèle plus fort qui tient aussi dans 12 Go : `bonsai-2:27b` (27B compressé, 8,3 Go, non testé
en Vulkan sur AMD) : `ollama pull bonsai-2:27b` puis `"llm_model": "bonsai-2:27b"` dans `config.json` de la tour.

## « Une fois par jour »

Pour que la tour se réveille chaque nuit, fasse les calculs en attente puis se rendorme :

```powershell
irm https://debian13.tail5aaaeb.ts.net/tower/install.ps1 -OutFile install.ps1
powershell -ExecutionPolicy Bypass -File install.ps1 -WakeAt 04:00
```

Et dans le `.env` du serveur, `GPU_WAIT_HOURS=24` : les VOD attendent la tour (24 h au plus) au lieu d'être
traitées par le serveur. Les lives ne l'attendent jamais.

## En cas de souci

- Journal : `%LOCALAPPDATA%\ClipTower\clip_tower.log`
- Vérification : `py %LOCALAPPDATA%\ClipTower\clip_tower.py --check`
- Réinstaller ou mettre à jour : relancer la commande d'installation (les modèles déjà téléchargés sont gardés).
- Arrêter la tour : Planificateur de tâches → « Clip Tour » → Désactiver.
