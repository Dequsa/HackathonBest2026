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

### Laptop, 2026-12-02, `./bench_intel.sh` (2 przebiegi, `3ff836b` -> `66b7a1c`: nakładka HUD + syrena)

| Klip | Rozdz. | FPS old | FPS new | callback ms old | callback ms new | JSONL |
|---|---|---|---|---|---|---|
| pos_uk_police_night | 720×1280 | 38,0 | 32,2 | 17,4 | 18,5 | różny (do sprawdzenia: syrena) |
| pos_uk_catford_police | 720×1280 | 25,1 | 25,4 | 18,9 | 18,7 | szum NPU |
| pos_pl_koszalin_ambulance | 720×1280 | 31,9 | 31,1 | 16,9 | 16,6 | **identyczny** |
| pos_uk_catford_police_360p | 360×640 | 33,8 | 37,5 | 16,3 | 15,7 | szum NPU |
| pos_pl_koszalin_ambulance_360p | 360×640 | 52,0 | 42,2 | 13,9 | 14,1 | szum NPU |

- Nakładka kosztuje 0–1 ms/klatkę (po `LINE_8`); wahania FPS między przebiegami są większe niż ten koszt.
- Callback 14–19 ms/klatkę pozwalałby na 55–70 FPS: przy obecnych 25–52 FPS ogranicza część na iGPU.
- `./setup_intel.sh` (klip Right Place, 720×1280): 40,5 FPS z kolejkami, 32,0 bez kolejek.
- Czasy modeli (setup): YOLO GPU 6,5 ms · CLIP NPU 18,0 ms · model belki NPU 4,1 ms (GPU 2,3, CPU 2,5) · YAMNet CPU ~7,5 ms co 0,5 s.

Klipy 360p (`clips/*_360p.mp4`: koszalin, catford zmniejszone z 720×1280 do 360×640) pokazują, jak FPS
zależy od rozdzielczości. Wykrywanie na nich jest takie samo albo lepsze (dev runner: koszalin pierwszy alarm
w klatce 30 zamiast 67, catford 684 zamiast 640 klatek z alarmem).

### Jakość, laptop, `./run_on_intel.sh` (2026-12-02)

0 fałszywych alarmów na 8 klipach `neg_*`, alarm na 18 z 19 klipów `pos_*` (pudło: sam odblask świateł bez
widocznego pojazdu; klip usunięty z repo razem z błędnie oznaczonym klipem z Warszawy).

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
