# Porownanie dwoch wersji projektu na klipach. Uruchamiaj z folderu repo, np.:
#   .\tools\porownaj\porownaj.ps1 main fix/no-floating-boxes --szybko
#   .\tools\porownaj\porownaj.ps1 main . --clips clips/pos_uk_police_night.mp4
# Wszystkie opcje: .\tools\porownaj\porownaj.ps1 --help
if (Test-Path 'C:\uvenv\hackathon') { $env:UV_PROJECT_ENVIRONMENT = 'C:\uvenv\hackathon' }
$env:PYTHONIOENCODING = 'utf-8'
uv run --with imageio-ffmpeg python -X utf8 "$PSScriptRoot\porownaj.py" @args
