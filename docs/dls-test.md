# Test DL Streamera na laptopie serwerowym (gałąź `feat/dls-decider`)

> **Historyczne:** ta gałąź jest już w `cyprian-up-to-date`. Dziś wystarczy `./setup_intel.sh` i
> `./run_on_intel.sh` (README.md). Potok poniżej ma od tego czasu jeszcze model belki (NPU), nakładkę
> `src/output/hud.py` i syrenę YAMNet; opis potoku: CLAUDE.md, sekcja Architecture.

Cel: sprawdzić, że runner DL Streamera (`src/runners/dls.py`) działa z pełną logiką (CLIP,
czerwone światła, sąsiedzi, Kalman, syrena) i ile jest szybszy od runnera `dev`.
Ogólna konfiguracja Dockera i sterowników: [intel-setup.md](intel-setup.md).

## Jak to działa

```
filesrc ! decodebin3 (dekodowanie, iGPU) ! gvadetect yolo11n (GPU) ! videoconvert ! BGRx
  ! gvapython src/runners/gva_callback.py  (CPU: Kalman, syrena, miganie x CLIP, JSON, rysowanie)
  ! gvafpscounter ! videoconvert ! vah264enc (kodowanie, iGPU) ! mp4mux ! filesink
```

`--tracker ours` (domyślnie): nasz tracker z Kalmanem w callbacku, `gvadetect` co klatkę.
`--tracker gvatrack`: tracker Intela (uwzględnia `detector.inference_interval`).
`--watermark`: dodatkowo wszystkie detekcje YOLO na wideo (debug).

## 1. Repo i modele (na hoście, poza Dockerem)

```bash
cd ~/HackathonBest2026
git fetch && git checkout feat/dls-decider && git pull
```

Klipy, YOLO i CLIP są w repo. CLIP ma wagi INT8 (88 MB, mieści się w limicie GitHuba; wynik
jak FP16 ±0,01 i ~2,7× szybciej). Sprawdź:
`ls -la models/clip_b32` → `image_encoder.bin` ~88 MB, `image_encoder.xml`, `text_embeds.npy`, `labels.json`.

W `config.yaml` ustaw:

```yaml
detector:
  device: GPU
classifier:
  device: CPU      # najpierw CPU; potem spróbuj GPU albo NPU
```

## 2. Kontener DL Streamera

```bash
docker run -it --rm \
  --device /dev/dri --device /dev/accel \
  --group-add $(stat -c %g /dev/dri/renderD128) \
  --group-add $(stat -c %g /dev/accel/accel0) \
  -v "$PWD":/work -w /work \
  intel/dlstreamer:2026.2.0-ubuntu24
```

W kontenerze (raz na start, zależności callbacku):

```bash
python3 -m pip install pyyaml opencv-python-headless numpy
gst-inspect-1.0 gvadetect gvapython vah264enc > /dev/null && echo "gst OK"
python3 -c "import openvino as ov; print(ov.Core().available_devices)"     # GPU i NPU?
python3 -m pytest -q tests/test_gva_callback.py tests/test_decision.py      # jeśli jest pytest
```

## 3. Jeden klip

```bash
python3 -m src.runners.dls clips/pos_us_fire_truck.mp4 --out out/dls --device GPU --print   # podgląd komendy
python3 -m src.runners.dls clips/pos_us_fire_truck.mp4 --out out/dls --device GPU
```

Na początku w terminalu powinny pojawić się linie:

```
[gva] detection label='car' label_id=2
```

**Jeśli zamiast `car` / `bus` / `truck` są inne nazwy albo `label=''`:** callback i tak bierze pojazdy
po `label_id` 2, 5, 7 (COCO). Jeśli `label_id` też jest inny, wklej te linie, to dopasujemy.

Wynik: `out/dls/pos_us_fire_truck_annotated.mp4` (ramki, `p_emerg`, FPS) i `out/dls/pos_us_fire_truck.jsonl`.

## 4. Porównanie z runnerem dev (szybkość i alarmy)

```bash
python3 scripts/compare_runners.py clips/pos_*.mp4 clips/neg_*.mp4 --device GPU
```

Tabela w `out/compare_runners.md`:

| kolumna | znaczenie |
|---|---|
| `fps` | klatki / sekundy całego przebiegu (z ładowaniem modeli; wideo pokazuje bieżący FPS) |
| `alerts`, `first` | klatki z alarmem, pierwsza klatka z alarmem |
| `agree` | w ilu % klatek oba runnery mówią to samo (powinno być wysoko) |

Różnice w `agree` są możliwe: DL Streamer dekoduje i skaluje obraz inaczej niż OpenCV.

## 5. Co odesłać

- `out/compare_runners.md`,
- linie `[gva] detection ...` z pierwszego uruchomienia,
- przy błędzie: `out/cmp_dls/<klip>.log` (albo cały komunikat z terminala),
- 1–2 zrzuty z `out/cmp_dls/*_annotated.mp4`.

## Typowe problemy

| Objaw | Co zrobić |
|---|---|
| `No module named src` / błąd importu w `gvapython` | uruchamiaj z katalogu repo (`-w /work`), nie przenoś `gva_callback.py` |
| `No module named yaml` / `cv2` | punkt 2: `pip install pyyaml opencv-python-headless numpy` |
| CLIP: `image_encoder.xml` not found | punkt 1: brak `models/clip_b32/` |
| brak alarmów nigdzie, linie `[gva]` z dziwnymi etykietami | odeślij linie `[gva] detection ...` |
| błąd kompilacji CLIP na NPU / GPU | `classifier.device: CPU` |
| `siren: off (...)` | normalne bez modelu YAMNet / ffmpeg; nie blokuje testu |
| `vah264enc` nie istnieje | sterowniki VA-API, patrz intel-setup.md; awaryjnie zamień w `dls.py` na `x264enc` |
