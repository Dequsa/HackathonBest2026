# Rozpoznawanie pojazdów służb, czerwone światła, OCR i tracking z Kalmanem

> **Historyczne (raport z 2026-12-01).** Aktualny stan: README.md i CLAUDE.md. Od tego czasu runner DL Streamera
> ma pełną logikę (CLIP, nasz tracker z Kalmanem, model belki, syrenę), a `DO-desquosa.md` i skrypty
> `compare_detectors.py` / `compare_trackers.py` usunięto (są w historii gita).
>
> **Uwaga (2026-12-01):** OCR został usunięty z kodu (`src/classify/ocr.py`, sekcja `ocr:` w configu, extra `ocr`). Fragmenty o OCR poniżej są historyczne.

Dokumentacja części „osoby 3” (stan: 2026-12-01). Szczegóły techniczne po angielsku:
[docs/emergency-classifier.md](emergency-classifier.md) oraz `docs/kalman-tracking.md`
(na gałęzi `feat/kalman-tracking`). Prośba o testy na prawdziwych klipach: [DO-desquosa.md](../DO-desquosa.md).

## 1. Podsumowanie

| Część | Co robi | Gałąź | Status |
|---|---|---|---|
| Klasyfikator CLIP | dla każdego podejrzanego pojazdu liczy `p_służby` (0–1): czy to pojazd służb | `feat/emergency-classifier` | gotowe, testy jednostkowe OK |
| Decyzja alarmu | alarm = miganie × `p_służby`; czerwone światła tylko dla pojazdów służb | `feat/emergency-classifier` | gotowe, progi niedostrojone |
| OCR napisów | czyta POLICE / POLICJA / AMBULANCE / STRAŻ … i podnosi `p_służby` | `feat/emergency-classifier` | gotowe, opcjonalne |
| Tracking z Kalmanem | ramka jedzie dalej, gdy coś na chwilę zasłoni pojazd; pojazd zachowuje ID | `feat/kalman-tracking` | gotowe, testy jednostkowe OK |
| Porównanie detektorów | yolo11n 640/960 × INT8/FP16 × próg 0.35/0.20 na klipach | `feat/emergency-classifier` | skrypt gotowy |
| Porównanie trackerów | stary vs Kalman na klipach, z nagraniami | `feat/kalman-tracking` | skrypt gotowy |

Wszystko przetestowano tylko na syntetycznych klipach i testach jednostkowych. Na prawdziwych
nagraniach z kamery nic jeszcze nie sprawdzono, więc wyniki poniżej to tylko kierunek. Żadna gałąź
nie jest zmergowana do `main` ani nie ma PR.

## 2. Gałęzie i commity

`feat/emergency-classifier` (wyszła z `main`, zawiera `main` do `2570afe`):

| Commit | Zmiana |
|---|---|
| `cc02dc8` | klasyfikator CLIP: eksport do OpenVINO, moduł, testy, dokumentacja |
| `673325a` | dołączenie najnowszego `main` (modele YOLO w repo) |
| `25ca339` | decyzja alarmu (CLIP × miganie) i czerwone światła dla pojazdów służb |
| `bd5c17b` | OCR napisów (RapidOCR na OpenVINO), opcjonalna grupa zależności `ocr` |
| `c285235` | `scripts/compare_detectors.py`, poprawka `scripts/export_model.py`, `DO-desquosa.md` |
| `648f705` | `DO-desquosa.md`: test 3 (tracker) |
| (ten commit) | ta dokumentacja, README, znane ograniczenia |

`feat/kalman-tracking` (wyszła z `main` `2570afe`, bez CLIP/OCR):

| Commit | Zmiana |
|---|---|
| `e1b4cfa` | filtr Kalmana w `src/tracking.py`, config, rozmiar klatki w `dev.py`, testy |
| `49b8390` | `scripts/compare_trackers.py` (stary vs Kalman, z nagraniami) |
| `ed4b0f8` | `docs/kalman-tracking.md`, linia w README |

Nie są w gicie (celowo): wyeksportowane modele (`models/clip_b32/`, `models/yolo11n_960_*`), klipy
(`clips/`), wyniki (`out/`). Każdy tworzy je u siebie skryptami poniżej.

## 3. Jak to działa

```
klatka → yolo11n → tracker (IoU + Kalman) → pojazdy z ID
  → logika migania (src/flash, bez zmian) uruchomiona 2×:  A: tylko niebieski,  B: niebieski + czerwony
  → pojazd zaczyna migać (podejrzany)?  → CLIP raz na 10 klatek → p_służby (wygładzane w czasie)
  → miga, a CLIP niepewny?              → OCR raz na 15 klatek (maks. 3 próby) → słowo → p_służby ≥ 0.9
  → decyzja dla każdego pojazdu (tabela niżej) → JSON + wideo (pod pojazdem napis p_emerg i słowo z OCR)
```

| `p_służby` | Kiedy alarm | Kolor napisu na wideo |
|---|---|---|
| ≥ 0.5 (`high`) | miganie niebieskie **lub czerwone** (B) | czerwony |
| 0.2–0.5 | tylko niebieskie (A), pewność migania ≥ 0.7 | pomarańczowy |
| < 0.2 (`low`) | nigdy (awaryjne, niebieskie elementy, odbicia na zwykłych autach) | szary |
| brak (pojazd za mały, jeszcze niesprawdzony) | jak dotąd: niebieskie (A) | brak napisu |

`confidence` w JSON = pewność migania × `p_służby`. Schemat JSON bez zmian.

**CLIP** (`src/classify/clip.py`): model OpenAI CLIP ViT-B/32 rozumie obraz i tekst. Porównuje wycinek
pojazdu z opisami („ambulance”, „police car”, „fire truck”… kontra „car”, „taxi”, „bus”, „tow truck”…)
i sumuje prawdopodobieństwo opisów służb. Bez treningu i niezależnie od kraju. Opisy tekstowe
koduje się raz przy eksporcie; w pipeline działa tylko część obrazowa na OpenVINO + numpy.

**OCR** (`src/classify/ocr.py`): RapidOCR (PaddleOCR PP-OCR) na OpenVINO czyta wycinek pojazdu i jego
lustrzane odbicie (AMBULANCE na masce). Dopasowanie słów jest odporne na błędy OCR: bez polskich
znaków (STRAŻ → STRAZ), 0→O, 1→I, 5→S, 1–2 złe litery. Lista 27 słów w kilku językach w `config.yaml`.
Brak słowa niczego nie zmienia.

**Kalman** (`src/tracking.py`, gałąź `feat/kalman-tracking`): każdy pojazd ma filtr Kalmana (położenie,
rozmiar, prędkość). Detekcje dopasowuje się do przewidzianej ramki. Zgubiony potwierdzony pojazd
(≥ 3 dopasowania) jedzie dalej po przewidywaniu do 30 klatek (~1 s) i zachowuje ID; nowy, niepotwierdzony
tylko 6 klatek. Rozmiar zamrożony podczas zasłonięcia; drugie dopasowanie po odległości środków;
ramki przycięte do kadru (wymóg JSON).

## 4. Pliki

| Plik | Gałąź | Opis |
|---|---|---|
| `src/classify/clip.py` | classifier | `EmergencyClassifier(frame, boxes)` → `p_służby` lub `None` |
| `src/classify/decision.py` | classifier | `EmergencyDecider`: 2× miganie, CLIP, OCR, decyzja, rysowanie `p_emerg` |
| `src/classify/ocr.py` | classifier | `TextReader(frame, box)` → słowo lub `None`; `match_keyword()` |
| `scripts/export_clip.py` | classifier | CLIP → `models/clip_b32/` (koder obrazu + wektory opisów) |
| `scripts/compare_detectors.py` (usunięty, w historii gita) | classifier | porównanie wariantów yolo11n → `out/compare_detectors.md` |
| `scripts/export_model.py` | classifier | poprawka: eksport ≠ 640 idzie do `yolo11n_<rozmiar>_*`, nie nadpisuje 640 |
| `src/runners/dev.py` | obie | classifier: `EmergencyDecider` gdy `classifier.enabled`; kalman: rozmiar klatki dla trackera |
| `src/config.py`, `config.yaml` | obie | sekcje `classifier:` i `ocr:`; nowe klucze `tracker:` |
| `pyproject.toml`, `uv.lock` | classifier | `transformers` w `export`; nowa grupa `ocr` (rapidocr); blokada `opencv-python-headless` |
| `src/tracking.py` | kalman | `BoxKalman`, `IouTracker` z przewidywaniem (to samo API) |
| `scripts/compare_trackers.py` (usunięty, w historii gita) | kalman | stary vs Kalman → `out/compare_trackers.md`, `--video` |
| `tests/test_classify.py`, `test_decision.py`, `test_ocr.py` | classifier | 36 nowych testów |
| `tests/test_tracking.py` | kalman | 6 nowych testów (2 dotychczasowe dostosowane) |
| `docs/emergency-classifier.md`, ten plik, `DO-desquosa.md` | classifier | dokumentacja, prośba o testy |
| `docs/kalman-tracking.md` | kalman | dokumentacja trackera |

Logika migania Kacpra (`src/flash/`) jest bez zmian na obu gałęziach.

## 5. Instalacja i uruchomienie

```bash
git checkout feat/emergency-classifier
uv sync --extra export --extra ocr
uv run --extra export python scripts/export_clip.py          # raz; ponownie po zmianie opisów w config.yaml
uv run --extra ocr python -m src.runners.dev clips/KLIP.mp4 --out out/
```

- Bez CLIP: `classifier.enabled: false`. Bez OCR: `ocr.enabled: false` (albo brak grupy `ocr`:
  pipeline wypisze `[ocr] disabled` i działa dalej). Modele OCR pobierają się przy pierwszym użyciu.
- Kalman: `git checkout feat/kalman-tracking`, potem zwykłe `uv run python -m src.runners.dev …`.
  Stare zachowanie: `kalman: false`, `coast_frames: 6`, `short_coast_frames: 6`,
  `max_missed_frames: 15`, `reassoc_dist: 0`.
- Jeśli `uv sync` zgłasza błąd formatu `uv.lock`: `uv self update` (lock zapisany przez uv 0.13).

## 6. Najważniejsze ustawienia

| Klucz | Wartość | Znaczenie |
|---|---|---|
| `classifier.enabled` | true | bramka CLIP włączona |
| `classifier.red_for_emergency` | true | czerwone miganie dla `p_służby ≥ high` |
| `classifier.high` / `low` | 0.5 / 0.2 | progi decyzji (do dostrojenia na klipach) |
| `classifier.mid_min_flash_conf` | 0.7 | wymagana pewność migania w strefie niepewnej |
| `classifier.interval_frames` | 10 | co ile klatek CLIP sprawdza podejrzany pojazd |
| `classifier.min_box_px` | 40 | mniejsze pojazdy nie są klasyfikowane |
| `classifier.device` | CPU | CPU / GPU / NPU |
| `ocr.enabled` | true | OCR włączony |
| `ocr.interval_frames` / `max_attempts` / `max_per_frame` | 15 / 3 / 1 | limity kosztu OCR |
| `ocr.boost` | 0.9 | `p_służby` po znalezieniu słowa |
| `tracker.kalman` | true | przewidywanie ruchu |
| `tracker.coast_frames` / `short_coast_frames` | 30 / 6 | podtrzymanie ramki: potwierdzone / nowe |
| `tracker.max_missed_frames` | 45 | po tylu klatkach bez detekcji pojazd jest zapominany |

## 7. Testy i wyniki

Testy jednostkowe: `feat/emergency-classifier` 60 przechodzi, `feat/kalman-tracking` 30, obie gałęzie
scalone z `main` razem: 66.

Wyniki na syntetycznych klipach 1080p (laptop i5-13420H, UHD Graphics), tylko orientacyjne:

| Test | Wynik |
|---|---|
| CLIP OpenVINO vs oryginał (Hugging Face) | różnica `p_służby` ≤ ~0.01 |
| CLIP na zwykłym autobusie / osobie / ulicy | `p_służby` 0.009 / 0.004 / 0.07 |
| Autobus z niebieską belką (fałszywy alarm) | alarm w 280/300 klatek → **0/300** z CLIP |
| Autobus z dużym napisem „POLICJA” + belka | alarm zostaje: 280/300, pierwszy w klatce 20 (sam CLIP: `p` 0.71–0.92) |
| OCR: wyrenderowane „POLICJA”, lustrzane „AMBULANCE” | odczytane poprawnie |
| Pojazd za „drzewem” ~1,3 s: stary tracker → Kalman | klatki z alarmem 81 → **142** / 300, pierwszy alarm bez zmian (20) |
| Pojazd za „drzewem” ~3 s | 139 → **175** / 300 |
| Wszystko razem (CLIP + OCR + Kalman), klip z drzewem | 2/300 klatek alarmu na zwykłym autobusie (ograniczenie, pkt 9) |

Wykrywanie małych pojazdów (wklejony autobus, pewność detekcji; obecny próg 0.35):

| Model | 40 px | 96 px | 144 px | 216 px | czas CPU / iGPU |
|---|---|---|---|---|---|
| 640 INT8 (obecny) | 0.18 | 0.00 | 0.15 | 0.78 | 17 / 11 ms |
| 640 FP16 | 0.42 | 0.00 | 0.34 | 0.87 | 32 / 15 ms |
| 960 INT8 | 0.06 | 0.49 | 0.54 | 0.80 | 33 / 22 ms |
| 960 FP16 | 0.23 | 0.63 | 0.58 | 0.86 | 67 / 27 ms |

Wniosek wstępny: INT8 obniża pewność małych obiektów, wejście 960 pomaga na średnich odległościach,
próg 0.20 nic nie kosztuje. Decyzja dopiero po `compare_detectors.py` na prawdziwych klipach.

Czego nie sprawdzono: prawdziwe nagrania (PL, USA, noc), napisy z kamery, czerwone światła na
prawdziwych belkach, czasy na laptopie serwerowym (Core Ultra 7 165U, NPU), runner DL Streamera.

## 8. Wydajność (i5-13420H, CPU)

| Element | Koszt |
|---|---|
| Cały pipeline z `main` (1080p) | ~17 FPS na CPU; wąskie gardło to CPU poza modelem: dekodowanie ~6 ms, przygotowanie obrazu ~7 ms, kodowanie ~10–12 ms, miganie ~5–7 ms |
| CLIP | ~40 ms na wycinek; średnio ~8 ms na klatkę (tylko podejrzane pojazdy, co 10 klatek) |
| Drugie przejście migania (czerwone) | ~4 ms na klatkę |
| OCR | ~20–170 ms na odczyt; średnio ~6 ms na klatkę przy limitach |
| Kalman | ~0.5 ms na klatkę przy 8 pojazdach |

Jeśli na laptopie serwerowym będzie za wolno: CLIP na NPU/GPU, rzadsza klasyfikacja stabilnych
pojazdów, `red_for_emergency: false`, `ocr.enabled: false`.

## 9. Znane ograniczenia

1. Progi `high` / `low` / `mid_min_flash_conf` są zgadnięte; trzeba je ustawić na prawdziwych klipach.
2. Częściowo zasłonięty pojazd dostaje niepewny wynik CLIP (autobus wyjeżdżający zza drzewa: 0.21
   zamiast ~0.05) i przy mocnym niebieskim miganiu daje krótki alarm (2 klatki w teście). Możliwe
   poprawki: `low: 0.25` albo pomijanie przyciętych ramek.
3. Pojazdy mniejsze niż `min_box_px` (40 px) nie są klasyfikowane: dla nich działa stara reguła
   (tylko niebieskie), więc dalekie czerwone światła (USA) nie dają alarmu.
4. Kalman przy częściowym zasłonięciu: przewidziana ramka zostaje za pojazdem; po wyjściu zza
   przeszkody YOLO może dać dwie ramki i nowe ID przejmuje pojazd (~11 klatek bez alarmu w teście).
5. Runner DL Streamera (`dls.py`, `gva_callback.py`) nie ma CLIP/OCR (używa `gvatrack`, nie Kalmana).
6. OCR wymaga grupy `ocr`; rapidocr ciągnie `opencv-python-headless`, które psuje okna OpenCV:
   `pyproject.toml` je blokuje (`[tool.uv] override-dependencies`).

## 10. Merge: konflikty i kolejność

Sprawdzone próbnym merge'em (osobny katalog, nic nie wypchnięto):

| Merge | Wynik |
|---|---|
| `main` ← `feat/emergency-classifier` | bez konfliktów (gałąź zawiera już `main`) |
| `main` ← `feat/kalman-tracking` | bez konfliktów |
| `main` ← obie nasze | bez konfliktów (`config.yaml`, `src/config.py`, `dev.py` scalone automatycznie); 66 testów OK, pipeline działa |
| `main` ← `feature/npu-lightbar` | **konflikty już teraz**: `config.yaml` (1), `src/flash/analyzer.py` (1), `src/runners/dev.py` (2), bo gałąź wyszła ze starszego `main` (bez PR #5) |
| (`main` + nasze) ← `feature/npu-lightbar` | te same + **2 dodatkowe** w `dev.py` (tworzenie trackera, wywołanie analizy) |

Jak rozwiązać konflikty z `feature/npu-lightbar`:

- `config.yaml`: zostawić oba kawałki: `ignore_regions` / `exclusive_ownership` w `flash:` oraz nową sekcję `lightbar:`.
- `src/flash/analyzer.py` (importy): suma importów: `blank_ignored`, `blank_other_vehicles` i importy z `src.flash.lightbar`.
- `src/runners/dev.py`:
  - `run(...)`: oba parametry, `ignore_regions` i `lightbar_device`; w `main()` oba argumenty `--ignore-region` i `--lightbar-device`;
  - tworzenie trackera: blok `LightbarStage` z `npu-lightbar` + `IouTracker(cfg.tracker, frame_size=(w, h))`;
  - analiza klatki: przy `decider` trzeba przekazać `hints` i `lb_cfg` do `analyze_frame`. To wymaga
    małej zmiany w `src/classify/decision.py` (`step(..., hints, lb_cfg)` przekazuje je do obu wywołań
    `analyze_frame`), a `lightbar.prune(...)` dostaje `decider.blue_state.tracks`. Bez `decider` kod z `npu-lightbar` bez zmian.

Proponowana kolejność:
1. Właściciel `feature/npu-lightbar` dołącza aktualny `main` u siebie (konflikty z PR #5 są jego).
2. `feat/kalman-tracking` po teście 3 z `DO-desquosa.md` (mała, niezależna zmiana).
3. `feat/emergency-classifier` po teście 2 i dostrojeniu progów.
4. Kto merguje jako drugi z `npu-lightbar`, rozwiązuje 2 dodatkowe konflikty w `dev.py` według listy wyżej.

## 11. Co dalej

1. Wyniki od Desquosy (`DO-desquosa.md`): progi CLIP, decyzja o czerwonych światłach, wybór detektora (640/960, INT8/FP16, próg), ocena Kalmana.
2. Pomiar na laptopie serwerowym: CLIP i OCR na NPU / GPU.
3. PR-y do `main` (najpierw Draft) w kolejności z pkt 10.
4. Opcjonalnie: CLIP/OCR w runnerze DL Streamera (`gvaclassify` na NPU).
