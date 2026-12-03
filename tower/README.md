# Tour gaming : les gros calculs sur ta carte graphique

Le serveur garde tout le reste (lives, file, publication). Quand ta tour Windows est allumée, elle prend :

| Calcul | Sur le serveur | Sur la tour (RX 6700 XT, 12 Go) |
|---|---|---|
| Transcription | Whisper small, processeur | **Whisper large-v3**, carte graphique (Vulkan) |
| IA (notes, titres, accroches, scripts d'actu) | qwen2.5:3b | **qwen2.5:14b** |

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

L'IA (Ollama) ne démarre pas toute seule : ouvre Ollama à la main quand tu veux que la tour réponde aux questions
de l'IA (qwen2.5:14b) ; sinon c'est l'IA du serveur (7b) qui s'en charge. Pour qu'elle démarre avec Windows et soit
relancée par la tour : option `-OllamaAutostart` de l'installation (ou `"ollama_autostart": true` dans
`%LOCALAPPDATA%\ClipTower\config.json`).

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
