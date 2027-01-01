# OrtariaCore @VERSION@ for Windows: the engine and its command, for your account only, without administrator rights.
#   irm https://github.com/OrtariaCore/OrtariaCore/releases/latest/download/install.ps1 | iex
#   $env:ORTARIACORE_HOME='folder'       where to put it (default: %LOCALAPPDATA%\OrtariaCore)
#   $env:ORTARIACORE_DOWNLOAD='address'  another place for the archive      $env:ORTARIACORE_NO_CHECK='1'  install without a card that fits
# Test version: never run on a real graphics card under Windows.
# ASCII only, with the accents written \u00e9: Windows PowerShell 5.1 may read this file in another encoding.
& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'
    $sum = '@SUM_WINDOWS@'
    $file = 'ortaria-moteur-windows-nvidia-x64.zip'
    $from = 'https://github.com/OrtariaCore/OrtariaCore/releases/download/@TAG@'
    if ($env:ORTARIACORE_DOWNLOAD) { $from = $env:ORTARIACORE_DOWNLOAD }
    $fr = (Get-UICulture).TwoLetterISOLanguageName -eq 'fr'
    if ($env:ORTARIA_LANG) { $fr = $env:ORTARIA_LANG -like 'fr*' }
    # The French text is decoded before the values come in: a folder may have backslashes.
    function Pick($a, $b, $v) { if ($fr) { $s = [regex]::Unescape($a) } else { $s = $b }; if ($v) { $s = $s -f $v }; $s }
    function Say($a, $b, $v) { Write-Host (Pick $a $b $v) }
    function Get-Sum($p) { (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash }
    function Drop($p) { if (Test-Path -LiteralPath $p) { Remove-Item -Recurse -Force -LiteralPath $p } }
    if (-not [Environment]::Is64BitOperatingSystem) { throw (Pick 'OrtariaCore demande un Windows 64 bits.' 'OrtariaCore needs a 64-bit Windows.') }
    $curl = Get-Command curl.exe, curl -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $curl) { throw (Pick 'Il faut curl.exe, fourni avec Windows 10 (2018) et les suivants.' 'curl.exe is needed; it comes with Windows 10 (2018) and later.') }

    # The card and its driver, before a download of 400 MB.
    $smi = Get-Command nvidia-smi -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1 | ForEach-Object { $_.Source }
    if (-not $smi -and $env:SystemRoot) { $s = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'; if (Test-Path -LiteralPath $s) { $smi = $s } }
    function Smi($what) {
        if (-not $smi) { return '' }
        $ErrorActionPreference = 'SilentlyContinue'      # in this function only: 5.1 makes an error of each line of stderr
        $r = & $smi "--query-gpu=$what" '--format=csv,noheader,nounits' 2>$null | Select-Object -First 1
        "$r".Trim()
    }
    $name = Smi 'name'; $driver = Smi 'driver_version'; $chip = Smi 'compute_cap'
    $bad = $true
    if ($driver -notmatch '^\d+') {
        Say "Aucune carte NVIDIA ne r\u00e9pond. OrtariaCore demande une GeForce RTX 3000, 4000 ou 5000 et le pilote NVIDIA 580 ou plus : https://www.nvidia.com/drivers" 'No NVIDIA card answers. OrtariaCore needs a GeForce RTX 3000, 4000 or 5000 and the NVIDIA driver 580 or newer: https://www.nvidia.com/drivers'
    } elseif ([int]($driver -replace '\D.*$', '') -lt 580) {
        Say '{0} : le pilote NVIDIA {1} est trop ancien, il faut la version 580 ou plus : https://www.nvidia.com/drivers' '{0}: the NVIDIA driver {1} is too old, version 580 or newer is needed: https://www.nvidia.com/drivers' @($name, $driver)
    } elseif ($chip -match '^([1-7]\.|8\.[0-5]$)') {
        Say '{0} : carte trop ancienne, il faut une GeForce RTX 3000, 4000 ou 5000.' '{0}: this card is too old, a GeForce RTX 3000, 4000 or 5000 is needed.' @($name)
    } else { $bad = $false; Say 'Carte : {0}, pilote {1}' 'Card: {0}, driver {1}' @($name, $driver) }
    if ($bad -and -not $env:ORTARIACORE_NO_CHECK) { throw (Pick "Rien n'est install\u00e9." 'Nothing is installed.') }

    $base = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'OrtariaCore'
    if ($env:ORTARIACORE_HOME) { $base = [IO.Path]::GetFullPath($env:ORTARIACORE_HOME) }
    $dir = Join-Path $base 'ortaria-moteur'; $new = Join-Path $base '.new'; $zip = Join-Path $base $file
    # The uninstallation erases what is ours by its name: never in a folder that is used for something else.
    if (-not (Test-Path -LiteralPath (Join-Path $base '.ortariacore')) -and (Get-ChildItem -Force -LiteralPath $base -ErrorAction SilentlyContinue | Where-Object { $_.Name -ne 'models' })) {
        throw (Pick '{0} contient d\u00e9j\u00e0 autre chose. Choisissez un dossier vide pour ORTARIACORE_HOME.' '{0} already has other things in it. Choose an empty folder for ORTARIACORE_HOME.' @($base))
    }
    New-Item -ItemType Directory -Force -Path $base | Out-Null
    New-Item -ItemType File -Force -Path (Join-Path $base '.ortariacore') | Out-Null
    Drop $new
    try {
        Say "T\u00e9l\u00e9chargement d'OrtariaCore @VERSION@..." 'Downloading OrtariaCore @VERSION@...'
        function Good { (Test-Path -LiteralPath $zip) -and (Get-Sum $zip) -eq $sum }
        # What was begun goes on; a file that cannot go on, or is of another version, starts again.
        if (-not (Good) -and (Test-Path -LiteralPath $zip)) { & $curl.Source -fL --progress-bar --retry 5 -C - -o $zip "$from/$file" }
        if (-not (Good)) {
            Drop $zip
            & $curl.Source -fL --progress-bar --retry 5 -o $zip "$from/$file"
            if ($LASTEXITCODE -ne 0) { throw (Pick "Le t\u00e9l\u00e9chargement a \u00e9chou\u00e9. Relancez cette commande." 'The download failed. Run this command again.') }
        }
        if (-not (Good)) {
            Drop $zip
            throw (Pick "Le fichier re\u00e7u n'est pas le bon : rien n'est install\u00e9. Relancez cette commande." 'The file received is not the right one: nothing is installed. Run this command again.')
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::ExtractToDirectory($zip, $new)
        $fresh = Join-Path $new 'ortaria-moteur'
        if (-not (Test-Path -LiteralPath (Join-Path $fresh 'ortariacore.exe'))) { throw (Pick "Archive incompl\u00e8te : rien n'est install\u00e9." 'The archive is not whole: nothing is installed.') }
        if (Test-Path -LiteralPath $dir) {
            # moved first: Windows refuses at once, with everything still there, when the engine runs
            try { Move-Item -LiteralPath $dir -Destination (Join-Path $new 'old') } catch { throw (Pick "OrtariaCore est en marche : arr\u00eatez-le (ortariacore stop, ou Ctrl+C), puis relancez cette commande." 'OrtariaCore is running: stop it (ortariacore stop, or Ctrl+C), then run this command again.') }
        }
        Move-Item -LiteralPath $fresh -Destination $dir
        Drop $zip
    } finally { Remove-Item -Recurse -Force -LiteralPath $new -ErrorAction SilentlyContinue }

    # The PATH of the user, read as it is written: its %VARIABLES% stay.
    if ($env:OS -eq 'Windows_NT') {
        $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
        $path = [string]$key.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
        if (($path -split ';') -notcontains $dir) {
            $key.SetValue('Path', ((@($path.TrimEnd(';'), $dir) | Where-Object { $_ }) -join ';'), [Microsoft.Win32.RegistryValueKind]::ExpandString)
            [Environment]::SetEnvironmentVariable('ORTARIACORE_PATH', $null, 'User')      # tells the open programs that the PATH changed
        }
        $key.Close()
    }
    if (($env:Path -split [IO.Path]::PathSeparator) -notcontains $dir) { $env:Path = $env:Path + [IO.Path]::PathSeparator + $dir }
    Say "OrtariaCore @VERSION@ est install\u00e9 dans {0}" 'OrtariaCore @VERSION@ is installed in {0}' @($base)
    # Where it is, for the programs that look for it.
    if ($env:APPDATA) {
        try {
            $conf = Join-Path $env:APPDATA 'OrtariaCore'
            New-Item -ItemType Directory -Force -Path $conf | Out-Null
            [IO.File]::WriteAllText((Join-Path $conf 'location'), $base + "`n")      # UTF-8, without a mark at its beginning
        } catch { }
    }
    Say "Ensuite : ortariacore    il conseille un mod\u00e8le pour votre ordinateur, le t\u00e9l\u00e9charge et le d\u00e9marre." 'Then: ortariacore    it advises a model for your computer, downloads it and starts it.'
    Say 'Ou, en deux commandes : ortariacore get qwen4, puis ortariacore run qwen4' 'Or, in two commands: ortariacore get qwen4, then ortariacore run qwen4'
    # Only when somebody is there to answer.
    if ([Environment]::UserInteractive -and -not [Console]::IsInputRedirected -and -not [Console]::IsOutputRedirected) {
        try { $yes = Read-Host (Pick 'Ouvrir OrtariaCore maintenant ? (o/n)' 'Open OrtariaCore now? (y/n)') } catch { $yes = '' }
        # Waits for the screen itself, not for the model that it may leave running (-Wait would).
        if ($yes -match '^[oOyY]') { (Start-Process -NoNewWindow -PassThru -FilePath (Join-Path $dir 'ortariacore.exe')).WaitForExit() }
    }
}
