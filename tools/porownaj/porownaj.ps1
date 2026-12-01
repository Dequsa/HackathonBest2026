# Porownanie dwoch wersji projektu (Windows). Z folderu repo, np.:
#   .\tools\porownaj\porownaj.ps1 origin/main origin/fix/no-floating-boxes
#   .\tools\porownaj\porownaj.ps1 origin/main . --szybko
# Wszystkie opcje: .\tools\porownaj\porownaj.ps1 --help   (instrukcja: tools\porownaj\README.md)
if (Test-Path 'C:\uvenv\hackathon') { $env:UV_PROJECT_ENVIRONMENT = 'C:\uvenv\hackathon' }
$env:PYTHONIOENCODING = 'utf-8'
Push-Location (Resolve-Path "$PSScriptRoot\..\..")   # repo root: pyproject.toml, clips/, models/
try {
    uv run --with imageio-ffmpeg python -X utf8 tools/porownaj/porownaj.py @args
} finally {
    Pop-Location
}
