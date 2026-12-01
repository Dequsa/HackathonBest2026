# Porównywarka wersji

Uruchamia dwie wersje projektu na tych samych klipach i pokazuje wyniki obok siebie w przeglądarce.

```powershell
.\tools\porownaj\porownaj.ps1 main fix/no-floating-boxes --szybko
```

macOS / Linux: `uv run --with imageio-ffmpeg python tools/porownaj/porownaj.py main fix/no-floating-boxes --szybko`

**A i B**: gałąź / tag / commit, `.` (aktualny katalog roboczy, razem z niezacommitowanymi zmianami) albo ścieżka do folderu z projektem.

| Opcja | Co robi |
|---|---|
| `--szybko` | 7 reprezentatywnych klipów zamiast wszystkich z `clips/` |
| `--clips clips/pos_*.mp4` | wybrane klipy (pliki lub wzorce) |
| `--config-a X` / `--config-b Y` | inny config dla A / B (ta sama wersja kodu z różnymi progami też działa) |
| `--device GPU` | urządzenie detektora dla obu wersji |
| `--out folder` | gdzie zapisać wyniki (domyślnie `../porownania` obok repo) |
| `--bez-otwierania` | nie otwieraj przeglądarki na końcu |

Jak działa:
- wersje z gita są wypakowywane (`git archive`) do `../porownania/wersje/`, repo nie jest zmieniane; `models/` jest podlinkowane z repo;
- każda wersja leci po kolei przez `src.runners.dev` (uczciwe FPS); wyniki są zapamiętywane po commicie + configu + klipie, więc drugi raz się nie liczą (`.` liczy się od nowa po każdej zmianie kodu);
- runner, który zapisał wyniki, ale zawiesił się przy wyjściu, jest ubijany po 15 s;
- filmy są konwertowane do H.264 (ffmpeg z pakietu `imageio-ffmpeg`), żeby grały w przeglądarce.

Strona `index.html`: karty podsumowania (zielone = lepszy wynik), tabela klipów, a po kliknięciu wiersza
oba filmy obok siebie, zsynchronizowane, z paskiem czasu (kiedy alarmuje A, kiedy B, ramka belki, różnice).
Klawisze: spacja = start/pauza, ←/→ = klatka, Shift+←/→ = 1 s, ↑/↓ = poprzedni/następny klip.

Miary bez ręcznych etykiet per klatka (klip `pos_*` / `neg_*` z nazwy pliku): czas do 1. alarmu,
% klatek z alarmem, przerwy w alarmie, stabilność ramki/belki (średnie IoU między kolejnymi klatkami),
% alarmów z ramką belki, FPS, błędy schematu JSON.
