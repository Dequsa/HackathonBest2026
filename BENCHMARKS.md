# Benchmarki

YOLO11n · OpenVINO FP16 · 640×640 · laptop prezentacyjny · `benchmark_app -t 15`

## Co na czym

| Urządzenie | Zadanie |
|---|---|
| **GPU** | detektor pojazdów (YOLO) |
| **NPU** | drugi model (np. belki świetlne) |
| **CPU** | śledzenie, analiza migania, JSON, rysowanie |

## Wyniki

Tryb opóźnienia (`-hint latency`), czyli jedna klatka na raz, jak w naszym potoku:

| Urządzenie | Opóźnienie | FPS |
|---|---|---|
| **GPU** | **5,0 ms** | **185** |
| NPU | 7,1 ms | 136 |
| CPU | 120 ms | 46 |

*(CPU zmierzone w trybie przepustowości, w trybie opóźnienia jeszcze nie.)*

Budżet na klatkę przy wideo 30 FPS to 33 ms. Detektor zajmuje ~5 ms, więc to nie on będzie ograniczał FPS.

Powtórzenie pomiarów: `bash scripts/benchmark.sh`
