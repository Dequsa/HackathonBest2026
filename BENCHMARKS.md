# Benchmarki

Laptop prezentacyjny: HP EliteBook 840 G11 · Core Ultra 7 165U · 32 GB · Ubuntu · OpenVINO widzi `CPU, GPU, NPU`.

## Co na czym (`--devices split`, domyślnie)

| Układ | Zadanie |
|---|---|
| **iGPU** | dekodowanie H.264 (`decodebin3`, VA-API), YOLO11n INT8 (`gvadetect`), kodowanie (`vah264enc`) |
| **NPU** | CLIP ViT-B/32 INT8, model belki świateł YOLO11n INT8 (asynchronicznie) |
| **CPU** | tracker, analiza migania, decyzja, JSONL, nakładka na wideo (`gvapython`), YAMNet |

## Cały potok (to raportuje nakładka FPS)

Zmierzone na laptopie przed nakładką HUD (commit `3ff836b` i wcześniej):

| Wariant | FPS |
|---|---|
| bez naszego callbacku w Pythonie (dekodowanie + YOLO + kodowanie) | ~84 |
| pełny potok, profil zasilania domyślny | ~17 |
| pełny potok, profil `performance` (skrypty włączają go same) | ~32 |

Wniosek: wąskim gardłem jest callback w Pythonie na CPU, nie sieci.
Optymalizacje callbacku nie zmieniają wyników (sprawdza to `scripts/golden.py`).

Nakładka HUD (`src/output/hud.py`) + zapis JSONL: ~1,6 ms/klatkę na desktopie (`scripts/profile_pipeline.py`, 720×1280).
Do zmierzenia na laptopie: `./bench_intel.sh` (porównuje z `3ff836b`, czyli koszt nakładki).

Klipy 360p (`clips/*_360p.mp4`: koszalin, catford zmniejszone z 720×1280 do 360×640) pokazują, jak FPS
zależy od rozdzielczości. Wykrywanie na nich jest takie samo albo lepsze (dev runner: koszalin pierwszy alarm
w klatce 30 zamiast 67, catford 684 zamiast 640 klatek z alarmem).

## Sam detektor (`benchmark_app`)

YOLO11n · OpenVINO **FP16** · 640×640 · `benchmark_app -t 15 -hint latency` (nasz potok używa INT8, więc jest jeszcze szybciej):

| Urządzenie | Opóźnienie | FPS |
|---|---|---|
| **GPU** | **5,0 ms** | **185** |
| NPU | 7,1 ms | 136 |
| CPU | 120 ms | 46 (tryb przepustowości) |

Budżet na klatkę przy 30 FPS to 33 ms; detektor na GPU zajmuje ~5 ms.

## Jak powtórzyć

```bash
./bench_intel.sh        # stary commit vs teraz: FPS, ms callbacku, czy JSONL identyczny
./profile_intel.sh      # macierz wariantów (bez kodowania, bez callbacku, bez paska JSON, bez modelu belki, va, cpu)
benchmark_app -m models/yolo11n_int8_openvino_model/yolo11n.xml -d GPU -hint latency -t 15   # sam detektor
uv run python scripts/profile_pipeline.py clips/x.mp4 --device CPU   # czasy etapów, dowolny komputer
```
