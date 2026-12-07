# Clip – installation de la tour gaming (Windows 10/11, carte AMD/NVIDIA/Intel)
#
# Fait tout, une seule fois :
#   1. installe Python, FFmpeg et Ollama (winget) ;
#   2. installe Whisper (whisper.cpp) avec calcul sur la carte graphique (Vulkan) ;
#   3. télécharge Whisper large-v3 et l'IA qwen3.5:9b ;
#   4. lance la tour à chaque ouverture de session (tâche planifiée « Clip Tour »), en fond, sans fenêtre.
#
# Lancement (PowerShell, pas besoin d'être administrateur ; Windows peut demander d'autoriser certaines installations) :
#   irm https://<ton-serveur>/tower/install.ps1 | iex
# ou, depuis le dossier tower du dépôt :
#   powershell -ExecutionPolicy Bypass -File install.ps1 -Server https://<ton-serveur> -Token <GPU_TOKEN>
# Options : -WakeAt 04:00 (réveille le PC chaque nuit pour les calculs), -LlmModel qwen3.5:9b (ou bonsai-2:27b à essayer), -CpuWhisper
# L'IA (Ollama) de la tour s'active/se désactive dans l'interface du serveur (tableau de bord), désactivée par défaut.
param(
    [string]$Server = "__CLIP_SERVER__",
    [string]$Token = "",
    [string]$LlmModel = "qwen3.5:9b",
    [string]$WhisperModel = "ggml-large-v3-q5_0.bin",
    [string]$WakeAt = "",
    [switch]$CpuWhisper
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # Invoke-WebRequest est 10 fois plus lent avec la barre de progression
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Dir = Join-Path $env:LOCALAPPDATA "ClipTower"
$Models = Join-Path $Dir "models"
$WhisperDir = Join-Path $Dir "whisper"
New-Item -ItemType Directory -Force -Path $Dir, $Models, $WhisperDir | Out-Null

function Step($t) { Write-Host "`n==> $t" -ForegroundColor Cyan }
function Ok($t) { Write-Host "    $t" -ForegroundColor Green }
function Warn($t) { Write-Host "    $t" -ForegroundColor Yellow }

function Refresh-Path {
    $m = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $u = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$m;$u;$env:LOCALAPPDATA\Microsoft\WinGet\Links"
    foreach ($v in "VULKAN_SDK") {
        $x = [Environment]::GetEnvironmentVariable($v, "Machine")
        if ($x) { Set-Item "env:$v" $x }
    }
}

function Winget-Install($id, $extra = @()) {
    Write-Host "    installation de $id…"
    & winget install -e --id $id --silent --accept-source-agreements --accept-package-agreements @extra | Out-Host
    Refresh-Path
}

function Download($url, $dest) {
    if ((Test-Path $dest) -and (Get-Item $dest).Length -gt 1MB) { Ok "déjà là : $(Split-Path $dest -Leaf)"; return }
    Write-Host "    téléchargement de $(Split-Path $dest -Leaf)…"
    & curl.exe -L --fail --retry 3 -C - -o "$dest.part" $url
    if ($LASTEXITCODE -ne 0) { throw "Téléchargement impossible : $url" }
    Move-Item -Force "$dest.part" $dest
}

if ($Server -like "__CLIP_*" -or -not $Server) {
    $Server = Read-Host "Adresse du serveur Clip (ex. https://debian13.tail5aaaeb.ts.net)"
}
$Server = $Server.TrimEnd("/")
if (-not $Token) { $Token = Read-Host "Jeton GPU_TOKEN (dans le fichier .env du serveur)" }
if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    throw "winget est introuvable : installe « App Installer » depuis le Microsoft Store puis relance."
}
Refresh-Path

# ---------- 1. Python, FFmpeg, Ollama ----------
Step "Python, FFmpeg et Ollama"
$py = $null
foreach ($cand in @("py -3", "python")) {
    try {
        $parts = $cand -split " "
        $cmdArgs = @($parts | Select-Object -Skip 1) + @("-c", "import sys; print(sys.executable)")
        $exe = & $parts[0] @cmdArgs 2>$null
        if ($exe -and (Test-Path $exe.Trim()) -and $exe -notmatch "WindowsApps") { $py = $exe.Trim(); break }
    } catch { }
}
if (-not $py) {
    Winget-Install "Python.Python.3.12"
    $py = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
    if (-not (Test-Path $py)) { $py = Join-Path $env:ProgramFiles "Python312\python.exe" }
}
if (-not (Test-Path $py)) { throw "Python introuvable après installation : redémarre la session puis relance." }
Ok "Python : $py"
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { Winget-Install "Gyan.FFmpeg" }
$ffmpeg = (Get-Command ffmpeg -ErrorAction SilentlyContinue).Source
if (-not $ffmpeg) { throw "FFmpeg introuvable après installation : redémarre la session puis relance." }
Ok "FFmpeg : $ffmpeg"
$ollamaExe = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
if (-not (Test-Path $ollamaExe) -and -not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Winget-Install "Ollama.Ollama"
} else {
    # Qwen 3.5 demande un Ollama récent
    & winget upgrade -e --id Ollama.Ollama --silent --accept-source-agreements --accept-package-agreements | Out-Null
}
if (-not (Test-Path $ollamaExe)) { $ollamaExe = (Get-Command ollama -ErrorAction SilentlyContinue).Source }
Ok "Ollama : $ollamaExe"

# ---------- 2. Whisper (whisper.cpp) sur la carte graphique ----------
Step "Whisper sur la carte graphique (Vulkan)"
$cli = Join-Path $WhisperDir "whisper-cli.exe"
function Install-Zip($url, $label) {
    $zip = Join-Path $env:TEMP "clip_whisper.zip"
    $tmp = Join-Path $env:TEMP "clip_whisper"
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
    & curl.exe -L --fail --retry 3 -o $zip $url
    if ($LASTEXITCODE -ne 0) { return $false }
    Expand-Archive -Force $zip $tmp
    $found = Get-ChildItem -Recurse -Path $tmp -Filter "whisper-cli.exe" | Select-Object -First 1
    if (-not $found) { return $false }
    Copy-Item -Force -Path (Join-Path $found.DirectoryName "*") -Destination $WhisperDir -Recurse
    Ok "$label installé"
    return $true
}

$releases = @()
try {
    $releases = Invoke-RestMethod "https://api.github.com/repos/ggml-org/whisper.cpp/releases?per_page=20" -Headers @{ "User-Agent" = "clip-tower" }
} catch { Warn "Liste des versions de whisper.cpp indisponible ($_)" }

$ready = $false
if ((Test-Path $cli) -and -not $CpuWhisper) {
    $ready = $true
    Ok "whisper-cli déjà installé"
}
if (-not $ready -and -not $CpuWhisper) {
    # a) version officielle déjà compilée avec Vulkan, si whisper.cpp en publie une
    foreach ($r in $releases) {
        $asset = $r.assets | Where-Object { $_.name -match "vulkan" -and $_.name -match "x64" -and $_.name -match "\.zip$" -and $_.name -notmatch "arm" } | Select-Object -First 1
        if ($asset) {
            Write-Host "    version Vulkan officielle trouvée : $($asset.name)"
            $ready = Install-Zip $asset.browser_download_url "whisper.cpp Vulkan $($r.tag_name)"
            break
        }
    }
}
if (-not $ready -and -not $CpuWhisper) {
    # b) sinon on la compile ici (une seule fois, 10 à 20 min) : outils de compilation Microsoft + Vulkan SDK
    Warn "Pas de version Vulkan toute prête : compilation de whisper.cpp (une seule fois, 10 à 20 min)…"
    try {
        if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { Winget-Install "Kitware.CMake" }
        if (-not $env:VULKAN_SDK) { Winget-Install "KhronosGroup.VulkanSDK" }
        $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
        $hasVc = (Test-Path $vswhere) -and (& $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
        if (-not $hasVc) {
            $vs = if (Test-Path $vswhere) { & $vswhere -products * -property installationPath | Select-Object -First 1 } else { $null }
            if ($vs) {
                # Build Tools déjà là (2022, 2026…) mais sans le compilateur C++ : on l'y ajoute
                Write-Host "    ajout du compilateur C++ à $vs…"
                Start-Process -Verb RunAs -Wait "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\setup.exe" -ArgumentList "modify --installPath `"$vs`" --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive --norestart"
            } else {
                Winget-Install "Microsoft.VisualStudio.2022.BuildTools" @("--override", "--passive --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended")
            }
            $hasVc = (Test-Path $vswhere) -and (& $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
            if (-not $hasVc) { throw "compilateur C++ (Visual Studio Build Tools) absent" }
        }
        if (-not $env:VULKAN_SDK) { throw "Vulkan SDK introuvable (VULKAN_SDK vide) : redémarre la session puis relance." }
        $tag = ($releases | Where-Object { -not $_.prerelease } | Select-Object -First 1).tag_name
        $src = if ($tag) { "https://github.com/ggml-org/whisper.cpp/archive/refs/tags/$tag.zip" } else { "https://github.com/ggml-org/whisper.cpp/archive/refs/heads/master.zip" }
        $zip = Join-Path $env:TEMP "whisper_src.zip"
        $srcDir = Join-Path $env:TEMP "whisper_src"
        Remove-Item -Recurse -Force $srcDir -ErrorAction SilentlyContinue
        & curl.exe -L --fail --retry 3 -o $zip $src
        Expand-Archive -Force $zip $srcDir
        $root = (Get-ChildItem $srcDir -Directory | Select-Object -First 1).FullName
        $cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
        if (-not $cmake -and (Test-Path "$env:ProgramFiles\CMake\bin\cmake.exe")) { $cmake = "$env:ProgramFiles\CMake\bin\cmake.exe" }
        if (-not $cmake) {  # winget l'installe parfois en version « portable » dans son dossier de paquets
            $cmake = (Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter cmake.exe -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
        }
        if (-not $cmake) { throw "CMake introuvable" }
        # via cmd : PowerShell 5 prend les simples avertissements de CMake (écrits sur stderr) pour des erreurs
        # générateur Visual Studio explicite : sinon CMake se rabat parfois sur NMake, absent
        $vsPath = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
        $gen = if ($vsPath -match "\\18\\") { "-G `"Visual Studio 18 2026`" -A x64" } elseif ($vsPath -match "\\2022\\") { "-G `"Visual Studio 17 2022`" -A x64" } else { "" }
        Remove-Item -Recurse -Force "$root\build" -ErrorAction SilentlyContinue
        cmd /c "`"$cmake`" $gen -S `"$root`" -B `"$root\build`" -DGGML_VULKAN=ON -DWHISPER_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release 2>&1"
        if ($LASTEXITCODE -ne 0) { throw "configuration cmake échouée" }
        cmd /c "`"$cmake`" --build `"$root\build`" --config Release -j 2>&1"
        if ($LASTEXITCODE -ne 0) { throw "compilation échouée" }
        $found = Get-ChildItem -Recurse -Path "$root\build" -Filter "whisper-cli.exe" | Select-Object -First 1
        if (-not $found) { throw "whisper-cli.exe absent après compilation" }
        Copy-Item -Force -Path (Join-Path $found.DirectoryName "*") -Destination $WhisperDir -Recurse
        Ok "whisper.cpp compilé avec Vulkan ($tag)"
        $ready = $true
    } catch {
        Warn "Compilation impossible : $_"
    }
}
if (-not $ready) {
    # c) dernier recours : version processeur (marche partout, plus lente)
    Warn "Whisper sur le processeur (plus lent). Relance l'installation plus tard pour réessayer la carte graphique."
    foreach ($r in $releases) {
        $asset = $r.assets | Where-Object { $_.name -eq "whisper-blas-bin-x64.zip" -or $_.name -eq "whisper-bin-x64.zip" } | Sort-Object name | Select-Object -First 1
        if ($asset -and (Install-Zip $asset.browser_download_url "whisper.cpp (processeur) $($r.tag_name)")) { $ready = $true; break }
    }
}
if (-not $ready) { throw "Impossible d'installer whisper.cpp." }

# ---------- 3. Modèles ----------
Step "Modèles (Whisper ~1 Go, IA ~9 Go : ça peut prendre un moment)"
Download "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$WhisperModel" (Join-Path $Models $WhisperModel)
try { Download "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin" (Join-Path $Models "ggml-silero-v5.1.2.bin") }
catch { Warn "Modèle anti-silence (VAD) non téléchargé : Whisper marchera sans." }

# Ollama sur la carte graphique : la RX 6000 n'est pas gérée par ROCm sous Windows, Vulkan oui
[Environment]::SetEnvironmentVariable("OLLAMA_VULKAN", "1", "User")
$env:OLLAMA_VULKAN = "1"
Get-Process -Name "ollama*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep 2
$app = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama app.exe"
if (Test-Path $app) { Start-Process $app } else { Start-Process $ollamaExe -ArgumentList "serve" -WindowStyle Hidden }
for ($i = 0; $i -lt 30; $i++) {
    try { Invoke-RestMethod "http://localhost:11434/api/version" | Out-Null; break } catch { Start-Sleep 2 }
}
& $ollamaExe pull $LlmModel
if ($LASTEXITCODE -ne 0) { Warn "Modèle $LlmModel non téléchargé : relance « ollama pull $LlmModel » plus tard." }
# Ollama ne démarre jamais avec Windows : la tour le lance seulement si l'IA est activée dans l'interface du serveur
Remove-Item (Join-Path ([Environment]::GetFolderPath("Startup")) "Ollama.lnk") -Force -ErrorAction SilentlyContinue
Get-Process -Name "ollama*", "llama-server*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Ok "IA Ollama : arrêtée, la tour la lance seulement si tu l'actives sur le tableau de bord"

# ---------- 4. Programme de la tour + démarrage automatique ----------
Step "Programme de la tour"
$here = if ($PSScriptRoot) { $PSScriptRoot } else { "" }
$script = Join-Path $Dir "clip_tower.py"
if ($here -and (Test-Path (Join-Path $here "clip_tower.py"))) {
    Copy-Item -Force (Join-Path $here "clip_tower.py") $script
} else {
    Invoke-WebRequest "$Server/tower/clip_tower.py" -OutFile $script -UseBasicParsing
}
$threads = [Math]::Max(4, [Math]::Min(8, [int]([Environment]::ProcessorCount / 2)))
$config = [ordered]@{
    server = $Server; token = $Token; name = $env:COMPUTERNAME
    whisper_cli = $cli; whisper_model = (Join-Path $Models $WhisperModel)
    vad_model = (Join-Path $Models "ggml-silero-v5.1.2.bin"); ffmpeg = $ffmpeg; threads = $threads
    ollama_url = "http://localhost:11434"; llm_model = $LlmModel
}
[IO.File]::WriteAllText((Join-Path $Dir "config.json"), ($config | ConvertTo-Json), (New-Object Text.UTF8Encoding $false))
Ok "Configuration : $Dir\config.json"

$pyw = Join-Path (Split-Path $py) "pythonw.exe"
if (-not (Test-Path $pyw)) { $pyw = $py }
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 99 -RestartInterval (New-TimeSpan -Minutes 1) -MultipleInstances IgnoreNew
$action = New-ScheduledTaskAction -Execute $pyw -Argument "`"$script`"" -WorkingDirectory $Dir
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
Register-ScheduledTask -TaskName "Clip Tour" -Action $action -Trigger $trigger -Settings $settings -Force `
    -Description "Clip : gros calculs (Whisper, IA) pour le serveur" | Out-Null
Ok "Tâche « Clip Tour » : démarre à chaque ouverture de session"
if ($WakeAt) {
    $wake = New-ScheduledTaskSettingsSet -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 8)
    $nightly = New-ScheduledTaskAction -Execute $pyw -Argument "`"$script`" --idle 30" -WorkingDirectory $Dir
    Register-ScheduledTask -TaskName "Clip Tour (nuit)" -Action $nightly -Trigger (New-ScheduledTaskTrigger -Daily -At $WakeAt) `
        -Settings $wake -Force -Description "Clip : réveille le PC pour les calculs puis le laisse se rendormir" | Out-Null
    Ok "Réveil du PC chaque jour à $WakeAt pour les calculs (il se rendort tout seul quand il n'y a plus rien)"
}

Step "Vérification"
& $py $script --check
$checkOk = $LASTEXITCODE -eq 0
Stop-ScheduledTask -TaskName "Clip Tour" -ErrorAction SilentlyContinue
Start-ScheduledTask -TaskName "Clip Tour"
if ($checkOk) {
    Write-Host "`nC'est prêt : la tour travaille en fond. Journal : $Dir\clip_tower.log" -ForegroundColor Green
} else {
    Write-Host "`nInstallé, mais la vérification signale un souci (voir ci-dessus). Journal : $Dir\clip_tower.log" -ForegroundColor Yellow
}
