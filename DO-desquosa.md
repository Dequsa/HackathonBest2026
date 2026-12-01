# Do Desquosa: prośba o wyniki testów na klipach

> **Uwaga (2026-12-01):** OCR został usunięty z kodu (`src/classify/ocr.py`, sekcja `ocr:` w configu, extra `ocr`). Fragmenty o OCR poniżej są historyczne.

Cześć! Nie mam u siebie Waszych nagrań, więc proszę o puszczenie dwóch testów na Twoim komputerze
z klipami i odesłanie wyników (wklej je na końcu tego pliku albo w komentarzu do PR / na czacie).
Oba testy niczego nie zmieniają w repo ani w `main`.

Gałąź: `feat/emergency-classifier` (rozpoznawanie pojazdów służb: CLIP + OCR + czerwone światła,
plus skrypt porównania detektorów).

## 0. Przygotowanie (raz)

```bash
git fetch
git checkout feat/emergency-classifier
uv sync --extra export --extra ocr
uv run --extra export python scripts/export_clip.py                                   # CLIP -> models/clip_b32/
uv run --extra export python scripts/export_model.py --weights yolo11n.pt --imgsz 960       # YOLO 960 INT8
uv run --extra export python scripts/export_model.py --weights yolo11n.pt --imgsz 960 --fp  # YOLO 960 FP16
```

Modele 960 trafiają do `models/yolo11n_960_*` (nie nadpisują zacommitowanego 640, nie idą do gita).

## 1. Późne wykrywanie pojazdów (yolo11n 640 vs 960, INT8 vs FP16, próg 0.35 vs 0.20)

```bash
uv run python scripts/compare_detectors.py clips/*.mp4 --device GPU
```

(`--device CPU` jeśli testujesz bez GPU; `--frames 900` = max klatek na klip.)
Wynik zapisuje się do `out/compare_detectors.md`. **Proszę o cały ten plik.**

Co znaczą kolumny: `first_h` = wysokość pojazdu w px, gdy pierwszy raz dostaje ramkę (mniej = wcześniej
wykryty), `lead` = ile klatek przed tym, jak pojazd ma 150 px, już był wykryty (więcej = lepiej),
`tracks` / `boxes/frame` = ile ramek (dużo więcej niż w innych wariantach = fałszywe ramki),
`det ms` = czas detektora.

## 2. CLIP + OCR + czerwone światła: alarmy z i bez klasyfikatora

Dla każdego klipu dwa przebiegi:

```bash
# z klasyfikatorem (config.yaml na tej gałęzi: classifier.enabled: true, ocr.enabled: true)
uv run --extra ocr python -m src.runners.dev clips/KLIP.mp4 --out out/on

# bez: w config.yaml ustaw classifier: enabled: false, potem
uv run python -m src.runners.dev clips/KLIP.mp4 --out out/off
```

**Proszę o:** linię `frames=... alert_frames=... first_alert_frame=... last_fps=...` z obu przebiegów
dla każdego klipu, plus krótko z obejrzenia `out/on/*_annotated.mp4`:

- prawdziwe pojazdy służb na sygnale: czy alarm jest, jaki kolor ma napis `p_emerg` pod pojazdem
  (czerwony = służby, pomarańczowy = niepewny, szary = nie-służby), czy pojawia się odczytane słowo (np. `'POLICE'`);
- fałszywe alarmy z wersji `off`: czy w `on` zniknęły;
- czerwone światła (USA / straż): czy dają alarm na pojazdach służb i czy nie dają na zwykłych autach
  (światła stop, awaryjne);
- pojazdy służb bez sygnału: brak alarmu w obu wersjach?

Jeśli coś się wysypie, wklej proszę traceback.

## 3. Tracker z filtrem Kalmana: czy ramka przetrwa zasłonięcie (drzewo, słup, inne auto)

To jest **inna gałąź**: `feat/kalman-tracking` (wyszła z `main`, bez CLIP/OCR, żeby testować sam tracker).
Nowy tracker przewiduje ruch pojazdu: gdy detektor go na chwilę zgubi, ramka jedzie dalej po
przewidzianej trasie (do ~1 s) i pojazd zachowuje ID, więc historia migania i alarm nie znikają.

```bash
git checkout feat/kalman-tracking
uv run python scripts/compare_trackers.py clips/*.mp4 --device GPU --video
git checkout feat/emergency-classifier     # powrót
```

Skrypt puszcza detektor raz na klatkę i porównuje stary tracker (ramka stoi, trzyma 6 klatek)
z nowym. Wynik zapisuje się do `out/compare_trackers.md`. **Proszę o cały ten plik.**

Co znaczą kolumny (Kalman powinien mieć: więcej `alert frames`, ten sam `first alert`,
mniej `track IDs` i `short tracks`):

- `alert frames`: klatki z alarmem;
- `first alert`: pierwsza klatka z alarmem;
- `alert gaps`: ile razy alarm zgasł i wrócił;
- `track IDs`: ile różnych ID (mniej = mniej gubienia i ponownego łapania tego samego pojazdu);
- `short tracks`: ramki żyjące < 10 klatek (śmieci / urwane ślady);
- `pred boxes/frame`: ramki pokazane z przewidywania, gdy detektor nie widział pojazdu.

Z `--video` w `out/trackers/<klip>_old.mp4` i `<klip>_kalman.mp4` są nagrania do porównania:
**zielona** ramka = wykryta, **pomarańczowa** z dopiskiem `pred` = przewidziana. Proszę zwrócić uwagę:

- czy pomarańczowa ramka podąża za pojazdem za drzewem / słupem, czy „ucieka” w bok;
- czy po wyjściu zza przeszkody pojazd ma to samo ID co przed;
- czy nie zostają „duchy”: pomarańczowe ramki w miejscach, gdzie pojazdu już nie ma.

## Wyniki

(tu wklej)
