# Essai d'OrtariaCore sur un PC Windows 11 : RTX 5070 Ti 16 Go, 32 Go de RAM.  Construit, vérifie que les réponses sont justes, puis mesure.
#   powershell -ExecutionPolicy Bypass -File essai.ps1 -Poids D:\modeles [-Sortie D:\resultats]
#   -Duree 10800                 secondes en tout pour l'essai, construction non comprise ; relancer la même commande continue
#   -Modeles "qwen4 nemochonk glimmer"     les modèles à essayer
#   -Refaire "nemochonk-1"       étapes à refaire même si elles ont réussi
#   -Essentiel                   sans le second passage
#   -Verifier                    dit ce qui manque, et rien d'autre
# N'installe rien : ce qui manque est nommé, puis il s'arrête.  Ne change aucun réglage du PC.
param(
    [string]$Poids = '',
    [string]$Sortie = '',
    [int]$Duree = 10800,
    [string]$Modeles = 'qwen4 nemochonk glimmer',
    [string]$Refaire = '',
    [string]$Generations = '120',
    [switch]$Essentiel,
    [switch]$Verifier
)
$ErrorActionPreference = 'Stop'
$ici = Split-Path -Parent $MyInvocation.MyCommand.Path
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
if (-not $Sortie) { $Sortie = Join-Path $ici 'resultats' }

Write-Host '=== 1. ce PC ==='
$pc = Get-CimInstance Win32_ComputerSystem
$os = Get-CimInstance Win32_OperatingSystem
Write-Host ("{0}, version {1} ; {2} ; RAM {3:N0} Gio" -f $os.Caption, $os.Version, (Get-CimInstance Win32_Processor | Select-Object -First 1).Name, ($pc.TotalPhysicalMemory / 1GB))
$smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if (-not $smi) { Write-Host 'nvidia-smi.exe introuvable : il manque le pilote NVIDIA.'; exit 3 }
& $smi.Source --query-gpu=name,driver_version,memory.total,memory.used --format=csv

$source = Join-Path $ici 'source'
$version = (Get-Content (Join-Path $ici 'VERSION') -TotalCount 1).Trim()
$marque = Join-Path $source 'VERSION-ESSAI'
if (-not (Test-Path $marque) -or (Get-Content $marque -TotalCount 1).Trim() -ne $version) {
    # une autre version : l'ancienne copie des sources est gardée sous un autre nom
    if (Test-Path $source) { $k = 1; while (Test-Path "$source-$k") { $k++ }; Rename-Item $source "$source-$k" }
    Write-Host "Sources : copie dans $source"
    Expand-Archive -Path (Join-Path $ici 'ortaria-source.zip') -DestinationPath $source
    Set-Content -Path $marque -Value $version -Encoding ASCII
}
$construire = Join-Path $source 'os\windows\construire.ps1'

Write-Host ''
Write-Host '=== 2. les outils ==='
$args2 = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $construire)
$shell = (Get-Process -Id $PID).Path
& $shell @args2 -Verifier
if ($LASTEXITCODE) { Write-Host "Ce qu'il faut installer est écrit dans $source\os\windows\INSTALLER.txt.  Puis relancez la même commande."; exit 3 }
if ($Verifier) { exit 0 }
if (-not $Poids) { Write-Host 'Donnez le dossier des modèles : -Poids D:\modeles'; exit 64 }
if (-not (Test-Path $Poids)) { Write-Host "Dossier des modèles introuvable : $Poids"; exit 64 }
$Poids = (Resolve-Path $Poids).Path.TrimEnd('\')
if (-not (Test-Path $Sortie)) { [void](New-Item -ItemType Directory $Sortie) }
$Sortie = (Resolve-Path $Sortie).Path.TrimEnd('\')

Write-Host ''
Write-Host '=== 3. construction ==='
$dossier = Join-Path $ici 'construit'
$journal = Join-Path $Sortie 'construction.log'
$ErrorActionPreference = 'Continue'
$debut = Get-Date
$p = Start-Process -FilePath $shell -ArgumentList ('-NoProfile -ExecutionPolicy Bypass -File "{0}" -Dossier "{1}" -Generations "{2}"' -f $construire, $dossier, $Generations) -NoNewWindow -PassThru -RedirectStandardOutput $journal -RedirectStandardError "$journal.erreurs"
$null = $p.Handle
Write-Host "en cours, 90 minutes au plus ; le détail est dans $journal"
$vu = ''
while (-not $p.WaitForExit(5000)) {
    $l = Get-Content $journal -Tail 1 -Encoding UTF8 -ErrorAction SilentlyContinue
    if ($l -and $l -ne $vu) { $vu = $l; Write-Host ("  " + $l) }
    if (((Get-Date) - $debut).TotalMinutes -gt 90) { & taskkill.exe /T /F /PID $p.Id | Out-Null; Write-Host 'TROP LONG : construction coupée après 90 minutes ; relancer reprend où elle en était'; exit 1 }
}
$p.WaitForExit()
if ($p.ExitCode) {
    Write-Host "LA CONSTRUCTION A ÉCHOUÉ, code $($p.ExitCode).  Les premières erreurs :"
    Select-String -Path $journal, "$journal.erreurs" -Pattern 'error|erreur|FAILED' -ErrorAction SilentlyContinue | Select-Object -First 15 | ForEach-Object { Write-Host ("  " + $_.Line) }
    Write-Host "À rapporter : le dossier $Sortie"
    exit 1
}
Write-Host ("construit en {0:N0} minutes" -f ((Get-Date) - $debut).TotalMinutes)

Write-Host ''
Write-Host '=== 4. justesse, puis vitesses ==='
Write-Host 'Fermez les jeux, le navigateur et ce qui se sert de la carte.  Ctrl-C arrête ; relancer continue.'
$programmes = Join-Path $dossier 'ortaria'
foreach ($d in 'requetes', 'textes', 'ref') { Copy-Item (Join-Path $ici $d) $programmes -Recurse -Force }
Copy-Item (Join-Path $ici 'VERSION') $programmes -Force
$options = @('--poids', $Poids, '--sortie', $Sortie, '--duree', "$Duree", '--modeles', $Modeles)
if ($Refaire) { $options += '--refaire'; $options += $Refaire }
if ($Essentiel) { $options += '--essentiel' }
& (Join-Path $programmes 'essai.exe') @options
$code = $LASTEXITCODE
Write-Host ''
switch ($code) {
    0 { Write-Host 'Tout est allé au bout.' }
    2 { Write-Host 'UN CALCUL EST FAUX : ne pas se servir de ces programmes.' }
    3 { Write-Host 'Il restait des étapes : relancez la même commande.' }
    default { Write-Host "Terminé avec des échecs, code $code." }
}
Write-Host "À lire : $Sortie\BILAN.txt.  À rapporter : tout le dossier $Sortie"
exit $code
