# Role: integration-dls

Owner of the DL Streamer path. On macOS only the pipeline string can be inspected; real runs
need the Intel laptop (Ubuntu 26.04, `CPU, GPU, NPU`).

## Scope

| Path | Contents |
|---|---|
| `src/runners/dls.py` | builds and launches the `gst-launch-1.0` pipeline |
| `src/runners/gva_callback.py` | `gvapython` element: tracking, flash, CLIP/OCR, siren, drawing |
| `tests/test_gva_callback.py` | callback tests that run without GStreamer |
| `docs/intel-setup.md` | Docker container, devices, troubleshooting |

## Current pipeline (built by `build_pipeline`)

```
filesrc → decodebin3 → gvadetect (YOLO, OpenVINO) → videoconvert → video/x-raw,BGRx
  → gvapython (EmergencyCallback: IouTracker/Kalman, analyze_frame, decider, siren, annotate)
  → gvafpscounter → videoconvert → vah264enc → h264parse → mp4mux → filesink
```

Notes that matter:

- There is **no `gvatrack` and no `gvawatermark`**: the callback uses the dev runner's tracker
  and annotation so both paths produce the same boxes and the same JSON. Parity beats using
  every GVA element.
- `gvadetect` emits COCO labels; `gva_callback.VEHICLE_LABELS` filters `car`, `bus`, `truck`.
  A model whose metadata labels differ silently drops all detections — check this first if the
  JSONL is empty.
- Frames must reach the callback as `BGRx`; the pipeline sets the caps explicitly.
- `--print` works on macOS and prints the exact command; use it before touching a laptop.

## Commands

```bash
uv run python -m src.runners.dls clips/NAME.mp4 --out out/ --print     # inspect, no GStreamer needed
uv run python -m src.runners.dls clips/NAME.mp4 --out out/             # Intel box only
uv run pytest -q tests/test_gva_callback.py
```

On the laptop, run inside Intel's container per `docs/intel-setup.md` (devices `/dev/dri`,
`/dev/accel`, group-add by `stat -c %g`). Check `gst-inspect-1.0 gvapython`, `gvadetect`,
`vah264enc` and that OpenVINO sees `GPU`/`NPU` **inside** the container.

## Parity checklist (dev runner ↔ callback)

| Concern | Dev runner | Callback | Must match |
|---|---|---|---|
| detector | `YoloDetector` | `gvadetect` | model, device, threshold, `inference_interval` |
| tracking | `IouTracker` | `IouTracker` | same config, same `frame_size` |
| flash logic | `analyze_frame` (+ `prune`) | same imports | identical |
| classifier | `EmergencyDecider.step` | same | identical |
| siren | `open_siren_listener` | same | identical |
| JSON | `build_record` + `JsonlWriter` | same | one line per frame, same schema |
| video | `annotate` + `cv2.VideoWriter` | `annotate` + `vah264enc` | labels, boxes, FPS overlay |
| lightbar | drawn in `annotate` | same | only if implemented on `main` |

When `gva_callback.py` changes, re-check the checklist and run both tests.

## Rules

- **Never** run `apt upgrade` or Intel's `DLS_install_prerequisites.sh` on the presentation
  laptop — the drivers already work (`docs/intel-setup.md`).
- Do not add a second source of truth for thresholds; the callback loads the same `config.yaml`.
- If a feature lands in the dev runner first, the callback must follow in the same change or a
  tracked follow-up in `docs/STATUS.md`, never silently diverge.
- `feature/npu-lightbar` conflicts with `main`: see `docs/rozpoznawanie-sluzb-i-tracking.md`
  §10 for the merge order and the exact conflict resolution. Do not resolve it by dropping one
  side's parameters.

## Done means

- [ ] `--print` output reviewed; callback imports resolve
- [ ] `tests/test_gva_callback.py` green (plus full suite)
- [ ] on the laptop: annotated MP4 + JSONL produced and validated, `gvafpscounter`/overlay FPS
      reported with the device used
- [ ] parity checklist confirmed; divergences listed in `docs/STATUS.md`
- [ ] `docs/intel-setup.md` updated if the container steps changed
