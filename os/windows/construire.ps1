# Construit OrtariaCore pour Windows 11, sans WSL.  N'installe rien, ne change aucun réglage du PC : ce qui manque est nommé, puis il s'arrête.
#   powershell -ExecutionPolicy Bypass -File os\windows\construire.ps1 [-Carte nvidia|amd] [-Dossier build-windows] [-Verifier]
#   -Generations "120"     une seule génération de GeForce, plus rapide : 86 RTX 30, 89 RTX 40, 120 RTX 50 (sinon les trois)
#   -Radeon gfx1100        génération de Radeon : gfx1100 RX 7900, gfx1101 RX 7800 et 7700, gfx1200 et gfx1201 RX 9000
#   -Taches 4              compilations en même temps ; sinon une par coeur, et une pour 5 Go de RAM
#   -Verifier              dit seulement ce qui est là et ce qui manque
# Résultat : DOSSIER\ortaria, un dossier qui se suffit : ortaria.exe, ds4-server.exe, les bibliothèques de la carte, assets, models.
param(
    [ValidateSet('nvidia', 'amd')][string]$Carte = 'nvidia',
    [string]$Dossier = '',
    [string]$Generations = '86;89;120',
    [string]$Radeon = 'gfx1100',
    [int]$Taches = 0,
    [switch]$Verifier
)
$ErrorActionPreference = 'Stop'
$ici = Split-Path -Parent $MyInvocation.MyCommand.Path
$racine = (Resolve-Path (Join-Path $ici '..\..')).Path
if (-not $Dossier) { $Dossier = Join-Path $racine 'build-windows' }
$manque = New-Object System.Collections.ArrayList

# --- Visual Studio 2022 ou 2026 : cl.exe, clang, CMake et Ninja viennent tous de lui ---
$vs = $null
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (Test-Path $vswhere) {
    $vs = & $vswhere -products '*' -latest -version '[17.0,19.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
}
$clang = $null; $clangxx = $null; $cmake = $null; $ninja = $null; $vcvars = $null
if ($vs) {
    $vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
    $clang = Join-Path $vs 'VC\Tools\Llvm\x64\bin\clang.exe'
    $cmake = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
    $ninja = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
    if (-not (Test-Path $vcvars)) { [void]$manque.Add('Visual Studio Build Tools : la charge de travail "Desktop development with C++" (vcvars64.bat absent)') }
    if (-not (Test-Path $clang) -and $Carte -eq 'nvidia') { [void]$manque.Add('Visual Studio Installer, Modifier, Composants individuels : "C++ Clang Compiler for Windows"') }
    if (-not (Test-Path $cmake) -or -not (Test-Path $ninja)) { [void]$manque.Add('Visual Studio Installer, Modifier, Composants individuels : "C++ CMake tools for Windows"') }
} else {
    [void]$manque.Add('Visual Studio Build Tools 2022, avec "Desktop development with C++" et le composant "C++ Clang Compiler for Windows" : voir os\windows\INSTALLER.txt')
}

# --- la carte ---
$cuda = $null; $hip = $null
if ($Carte -eq 'nvidia') {
    $choix = @()
    if ($env:CUDA_PATH) { $choix += $env:CUDA_PATH }
    $base = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA'
    if (Test-Path $base) { $choix += Get-ChildItem $base -Directory | Sort-Object { [version]($_.Name -replace '[^0-9.]', '') } -Descending | ForEach-Object { $_.FullName } }
    foreach ($c in $choix) {
        $n = Join-Path $c 'bin\nvcc.exe'
        if (-not $cuda -and (Test-Path $n)) {
            $v = (& $n --version | Out-String)
            if ($v -match 'release (\d+)\.(\d+)' -and [int]$Matches[1] -ge 13) { $cuda = $c }
        }
    }
    if (-not $cuda) { [void]$manque.Add('CUDA Toolkit 13 pour Windows (nvcc) : voir os\windows\INSTALLER.txt') }
    elseif (-not (Test-Path (Join-Path $cuda 'include\cub')) -and -not (Test-Path (Join-Path $cuda 'include\cccl\cub'))) { [void]$manque.Add('CUDA Toolkit : le composant Development / Libraries (dossier include\cub absent)') }
} else {
    if ($env:HIP_PATH -and (Test-Path (Join-Path $env:HIP_PATH 'bin\clang++.exe'))) { $hip = $env:HIP_PATH.TrimEnd('\') }
    if (-not $hip) { [void]$manque.Add('AMD HIP SDK pour Windows, 7.1 ou plus (variable HIP_PATH, bin\clang++.exe) : voir os\windows\INSTALLER.txt') }
    else { $clang = Join-Path $hip 'bin\clang.exe'; $clangxx = Join-Path $hip 'bin\clang++.exe' }
}

if ($vs) { Write-Host "Visual Studio : $vs" }
if ($cuda) { Write-Host "CUDA : $cuda" }
if ($hip) { Write-Host "HIP : $hip" }
if ($manque.Count) {
    Write-Host ''
    Write-Host 'IL MANQUE, et rien n''a été installé :'
    foreach ($m in $manque) { Write-Host "  - $m" }
    exit 3
}
if ($Verifier) { Write-Host 'Tout est là pour construire.'; exit 0 }

# --- l'environnement de cl.exe, pour ce programme seulement ---
if (-not (Test-Path $Dossier)) { [void](New-Item -ItemType Directory $Dossier) }
$bat = Join-Path $Dossier 'environnement.cmd'
Set-Content -Path $bat -Encoding Default -Value @('@echo off', "call `"$vcvars`" >nul 2>&1", 'set')
foreach ($l in (& $env:ComSpec /c $bat)) {
    if ($l -match '^([^=]+)=(.*)$') {
        $nom = $Matches[1]; $valeur = $Matches[2]
        if ([Environment]::GetEnvironmentVariable($nom) -cne $valeur) { [Environment]::SetEnvironmentVariable($nom, $valeur, 'Process') }
    }
}
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { Write-Host 'cl.exe introuvable après vcvars64.bat'; exit 3 }

if ($Taches -le 0) {
    $ram = [math]::Floor((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 5GB)
    $Taches = [math]::Max(1, [math]::Min([Environment]::ProcessorCount, $ram))
}
function Barres([string]$p) { return $p.Replace('\', '/') }
$options = @('-G', 'Ninja', '-S', (Barres $ici), '-B', (Barres $Dossier), "-DCMAKE_MAKE_PROGRAM=$(Barres $ninja)", "-DCARD=$Carte", "-DCLANG=$(Barres $clang)")
if ($Carte -eq 'nvidia') { $options += "-DNVCC=$(Barres (Join-Path $cuda 'bin\nvcc.exe'))"; $options += "-DCUDA_ARCHS=$Generations" }
else { $options += "-DHIP_CLANG=$(Barres $clangxx)"; $options += "-DHIP_ROOT=$(Barres $hip)"; $options += "-DROCM_ARCH=$Radeon" }
# Windows PowerShell prend pour une erreur ce qu'un programme écrit sur la sortie d'erreur : ici, seul son code de fin compte
$ErrorActionPreference = 'Continue'
& $cmake @options
if ($LASTEXITCODE) { Write-Host "cmake a échoué, code $LASTEXITCODE"; exit 1 }
Write-Host "Compilation, $Taches à la fois.  Les fichiers de la carte prennent plusieurs minutes chacun."
$debut = Get-Date
& $ninja -C $Dossier -k 0 -j $Taches
if ($LASTEXITCODE) { Write-Host "la compilation a échoué, code $LASTEXITCODE ; relancer la même commande reprend où elle s'est arrêtée"; exit 1 }

# --- les bibliothèques à côté des programmes : l'utilisateur n'installe que le pilote de sa carte ---
$sortie = Join-Path $Dossier 'ortaria'
if ($Carte -eq 'nvidia') {
    foreach ($nom in 'cublas64_13.dll', 'cublasLt64_13.dll') {
        $dll = $null
        foreach ($d in 'bin\x64', 'bin') { $p = Join-Path (Join-Path $cuda $d) $nom; if (-not $dll -and (Test-Path $p)) { $dll = $p } }
        if (-not $dll) { Write-Host "$nom introuvable dans $cuda"; exit 1 }
        foreach ($d in $sortie, (Join-Path $sortie 'essai')) { Copy-Item $dll $d -Force }
    }
}
Copy-Item (Join-Path $ici 'LISEZMOI.txt') $sortie -Force
Write-Host ("Fini en {0:N0} minutes : {1}" -f ((Get-Date) - $debut).TotalMinutes, $sortie)
exit 0
