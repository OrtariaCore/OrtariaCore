# The application is no longer here: OrtariaCore is the engine.  ASCII only: Windows PowerShell 5.1 may read this file in another encoding.
& {
    $fr = (Get-UICulture).TwoLetterISOLanguageName -eq 'fr'
    if ($env:ORTARIA_LANG) { $fr = $env:ORTARIA_LANG -like 'fr*' }
    if ($fr) { $lines = @(
        "L'application change de nom : elle revient bient\u00f4t, \u00e0 part, sous le nom d'Ortaria.",
        "OrtariaCore est maintenant le moteur seul. Rien n'a \u00e9t\u00e9 install\u00e9 ni chang\u00e9 sur votre ordinateur :",
        "si vous avez d\u00e9j\u00e0 l'application 0.2.0, elle reste l\u00e0, avec vos mod\u00e8les et vos conversations.",
        'Pour installer le moteur : https://github.com/OrtariaCore/OrtariaCore')
    } else { $lines = @(
        'The application is changing its name: it comes back soon, on its own, as Ortaria.',
        'OrtariaCore is now the engine only. Nothing was installed or changed on your computer:',
        'if you already have the application 0.2.0, it stays there, with your models and your conversations.',
        'To install the engine: https://github.com/OrtariaCore/OrtariaCore') }
    $lines | ForEach-Object { Write-Host ([regex]::Unescape($_)) }
}
