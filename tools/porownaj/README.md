# Porównywarka wersji: instrukcja

Uruchamia dwie wersje projektu na tych samych klipach i pokazuje wyniki obok siebie w przeglądarce:
tabela wyników + oba filmy z adnotacjami zsynchronizowane, z paskiem czasu alarmów.

## Jak odpalić

Zawsze z **głównego folderu repo** (tam, gdzie jest `pyproject.toml`). Wymaga `uv` i klipów w `clips/`.

**Windows (PowerShell):**

```powershell
.\tools\porownaj\porownaj.ps1 origin/main origin/fix/no-floating-boxes
```

Jeśli PowerShell blokuje skrypt („execution policy”), najpierw (tylko dla tego okna):
`Set-ExecutionPolicy -Scope Process Bypass`

**macOS (Terminal):**

```bash
./tools/porownaj/porownaj.sh origin/main origin/fix/no-floating-boxes
```

Jeśli macOS zgłosi „permission denied”: `chmod +x tools/porownaj/porownaj.sh`.
To samo bez skryptu: `uv run --with imageio-ffmpeg python tools/porownaj/porownaj.py origin/main origin/fix/no-floating-boxes`

Pierwsze uruchomienie dociąga `imageio-ffmpeg` (~40 MB, ffmpeg do konwersji filmów pod przeglądarkę).
Na końcu strona z wynikami otwiera się sama; leży w `../porownania/` obok repo (nie w repo).

## Co porównać (A i B)

- gałąź / tag / commit: `origin/main`, `origin/fix/no-floating-boxes`, `38a3edf`
  (jeśli nie masz gałęzi lokalnie, narzędzie samo weźmie `origin/<nazwa>`; najpierw `git fetch`);
- `.` = Twój aktualny kod, razem z niezacommitowanymi zmianami;
- ścieżka do innego folderu z projektem.

## Klipy

Domyślnie: **wszystkie pozytywne** klipy z `clips/` (`pos_*`) + **2 negatywne**
(`neg_uk_road_rage_night_dashcam`, noc, i `neg_uk_red_light_day_dashcam`, dzień).

| Opcja | Co robi |
|---|---|
| `--szybko` | 5 pozytywnych + te same 2 negatywne (kilka minut) |
| `--wszystkie` | wszystkie klipy z `clips/`, łącznie ze wszystkimi negatywnymi |
| `--clips clips/pos_uk_police_night.mp4` | wybrane klipy (pliki lub wzorce, np. `clips/pos_*.mp4`) |
| `--config-a X` / `--config-b Y` | inny config dla A / B (ta sama wersja kodu z różnymi progami też działa) |
| `--device GPU` | urządzenie detektora dla obu wersji (na macOS tylko CPU) |
| `--out folder` | gdzie zapisać wyniki (domyślnie `../porownania`) |
| `--bez-otwierania` | nie otwieraj przeglądarki na końcu |

## Strona z wynikami

- **Karty** u góry: podsumowanie A i B, zielone tło = lepszy wynik.
- **Tabela**: każdy klip, A obok B. Kliknięcie wiersza otwiera odtwarzacz.
- **Odtwarzacz**: filmy A i B obok siebie, zsynchronizowane; ±1 klatka, ±1 s, prędkość 0,25×–2×,
  „następna różnica” skacze do klatki, w której A i B się różnią.
- **Pasek czasu** pod filmami: kiedy alarmuje A, kiedy B, kiedy jest ramka belki, gdzie się różnią;
  kliknięcie przewija oba filmy.
- Klawisze: spacja = start/pauza, ←/→ = klatka, Shift+←/→ = 1 s, ↑/↓ = poprzedni/następny klip.

Miary (klip pozytywny/negatywny wynika z nazwy pliku, nie ma etykiet per klatka, więc nie ma F1):
czas do 1. alarmu, % klatek z alarmem, przerwy w alarmie, stabilność ramki i belki (średnie IoU
między kolejnymi klatkami), % alarmów z ramką belki, FPS całego pipeline'u, błędy schematu JSON.

## Jak to działa

- Wersje z gita są wypakowywane (`git archive`) do `../porownania/wersje/`; repo nie jest zmieniane.
  `models/` jest podlinkowane z repo (`models/clip_b32` musi być u Ciebie wyeksportowany:
  `scripts/export_clip.py`).
- Wersje lecą po kolei przez `src.runners.dev` (uczciwe FPS). Wyniki są zapamiętywane
  (commit + config + klip), więc druga taka sama wersja się nie liczy; `.` liczy się od nowa po każdej zmianie.
- Runner, który zapisał wyniki, ale zawiesił się przy wyjściu, jest ubijany po 15 s.
