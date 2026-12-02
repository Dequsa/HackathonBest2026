#!/usr/bin/env bash
# One command on the Intel laptop: build the DL Streamer image, run every clip, show the videos.
#
#   ./run_on_intel.sh                         # all clips in clips/, devices split GPU/NPU/CPU
#   ./run_on_intel.sh clips/pos_uk*.mp4       # only these clips
#   ./run_on_intel.sh --devices cpu           # presets: split (default) | gpu | cpu | config
#   ./run_on_intel.sh --clip-device GPU       # any src/runners/dls.py flag is passed through
#   ./run_on_intel.sh --play each             # play each video right after its clip
#   ./run_on_intel.sh --play end              # play all videos at the end (default: no playback)
#   ./run_on_intel.sh --build                 # force an image rebuild first
#   ./run_on_intel.sh --ui                    # live web UI instead: open http://localhost:8765, pick a
#                                             #   clip, it plays in real time with the detections
#
# Devices: the split saved by ./setup_intel.sh (.intel_devices) if present, else --devices split
# (decode + YOLO + encode on the iGPU, CLIP on the NPU, siren + flash logic on the CPU).
# Results: out/intel_<date>/<clip>_annotated.mp4, <clip>.jsonl, <clip>.log and summary.txt.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
IMAGE="${IMAGE:-emergency-dls}"
OUT="out/intel_$(date +%Y%m%d_%H%M)"
PLAY="none"
BUILD=0
UI=0
DEVICES=""
clips=()
flags=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --play) PLAY="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --build) BUILD=1; shift ;;
    --devices) DEVICES="$2"; shift 2 ;;
    --ui) UI=1; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    --*) flags+=("$1"); if [[ $# -gt 1 && "$2" != --* && ! -f "$2" ]]; then flags+=("$2"); shift; fi; shift ;;
    *) clips+=("$1"); shift ;;
  esac
done

# Laptop power mode: "performance" roughly doubled FPS on the Intel laptop (17 -> 35) with the
# same results; the Python callback runs on one core and suffers most from power saving.
if command -v powerprofilesctl >/dev/null && [[ "$(powerprofilesctl get 2>/dev/null)" != "performance" ]]; then
  powerprofilesctl set performance 2>/dev/null && echo "== power profile set to performance"     || echo "== power profile is $(powerprofilesctl get); run: powerprofilesctl set performance"
fi
command -v docker >/dev/null || { echo "docker not found: install Docker first" >&2; exit 1; }

# All clips by default; the long "Alarmowo ..." compilation last.
if [[ ${#clips[@]} -eq 0 ]]; then
  while IFS= read -r f; do clips+=("$f"); done < <(ls clips/*.mp4 2>/dev/null | grep -v '/Alarmowo' | sort)
  while IFS= read -r f; do clips+=("$f"); done < <(ls clips/Alarmowo*.mp4 2>/dev/null)
fi
[[ ${#clips[@]} -gt 0 ]] || { echo "no clips found (put .mp4 files in clips/)" >&2; exit 1; }

echo "== Intel devices on this machine"
[[ -e /dev/dri ]] && echo "   iGPU: $(ls /dev/dri | tr '\n' ' ')" || echo "   iGPU: /dev/dri missing (GPU stages will fail; try --devices cpu)"
[[ -e /dev/accel ]] && echo "   NPU:  $(ls /dev/accel | tr '\n' ' ')" || echo "   NPU:  /dev/accel missing (use --clip-device GPU or --devices gpu)"

if [[ $BUILD -eq 1 ]] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "== building image $IMAGE"
  ./run.sh --build || exit 1
fi

dev_opts=()
for dev in /dev/dri /dev/accel; do
  [[ -e "$dev" ]] || continue
  dev_opts+=(--device "$dev")
  for node in "$dev"/*; do dev_opts+=(--group-add "$(stat -c %g "$node")"); done
done
echo "== OpenVINO devices inside the container:"
docker run --rm "${dev_opts[@]}" --entrypoint python3 "$IMAGE" \
  -c "import openvino as ov; c = ov.Core(); [print('  ', d, c.get_property(d, 'FULL_DEVICE_NAME')) for d in c.available_devices]" \
  || echo "   (could not query devices)"

player() {  # first video player found on the host
  for p in mpv ffplay vlc gst-play-1.0 xdg-open; do command -v "$p" >/dev/null && { echo "$p"; return; }; done
}
play() {
  local f="$1" p; p="$(player)"
  [[ -n "$p" ]] || { echo "   (no video player found: install mpv)"; return; }
  echo "   playing $f  (close the window to continue)"
  case "$p" in
    mpv) mpv --really-quiet "$f" ;;
    ffplay) ffplay -autoexit -loglevel error "$f" ;;
    vlc) vlc --play-and-exit "$f" 2>/dev/null ;;
    *) "$p" "$f" ;;
  esac
}

# Device flags: explicit --devices > split saved by setup_intel.sh > the "split" preset
dev_flags=()
if [[ -n "$DEVICES" ]]; then
  dev_flags=(--devices "$DEVICES")
elif [[ -s .intel_devices ]]; then
  read -r -a dev_flags < <(grep -v '^#' .intel_devices | head -1)
else
  dev_flags=(--devices split)
fi

if [[ $UI -eq 1 ]]; then  # live web UI: the same DL Streamer pipeline, played in real time in the browser
  ui_flags=(--out "$OUT")
  if [[ "${dev_flags[0]}" == "--devices" ]]; then
    ui_flags+=(--devices "${dev_flags[1]}")
  else
    ui_flags+=(--runner-args "${dev_flags[*]}")  # the split saved by setup_intel.sh, preset "saved" in the UI
  fi
  [[ ${#flags[@]} -gt 0 ]] && echo "   (ignored with --ui: ${flags[*]})"
  exec ./run.sh --ui "${ui_flags[@]}"
fi

trap 'echo; echo "== stopped (Ctrl+C); results so far in $OUT"; exit 130' INT

mkdir -p "$OUT"
echo "== ${#clips[@]} clips -> $OUT  (devices: ${dev_flags[*]} ${flags[*]-})"
videos=()
i=0
for clip in "${clips[@]}"; do
  i=$((i + 1))
  name="$(basename "${clip%.mp4}")"
  echo "[$i/${#clips[@]}] $name"
  start=$(date +%s)
  ./run.sh "$clip" --out "$OUT" "${dev_flags[@]}" ${flags[@]+"${flags[@]}"} > "$OUT/$name.log" 2>&1
  rc=$?
  secs=$(( $(date +%s) - start ))
  fps=$(grep -o 'pipeline [0-9.]* FPS' "$OUT/$name.log" | tail -1 | grep -o '[0-9.]*')
  [[ -n "$fps" ]] || fps=$(grep -o 'FpsCounter(overall[^)]*): total=[0-9.]*' "$OUT/$name.log" | tail -1 | grep -o '[0-9.]*$')
  echo "   exit=$rc  ${secs}s  fps=${fps:-?}  log: $OUT/$name.log"
  [[ $rc -eq 0 ]] || tail -5 "$OUT/$name.log" | sed 's/^/   | /'
  video="$OUT/${name}_annotated.mp4"
  if [[ $rc -eq 0 && -s "$video" ]]; then
    videos+=("$video")
    [[ "$PLAY" == "each" ]] && play "$video"
  fi
done

echo "== summary (pos_* should alert, neg_* should not)"
python3 - "$OUT" <<'EOF' | tee "$OUT/summary.txt"
import glob, json, os, sys
out = sys.argv[1]
print(f"{'clip':58} {'frames':>6} {'alerts':>6} {'alert%':>6} {'first@':>7}")
for f in sorted(glob.glob(os.path.join(out, "*.jsonl")), key=lambda p: ("Alarmowo" in p, p)):
    act = [json.loads(l).get("emergency_active", False) for l in open(f, encoding="utf-8") if l.strip()]
    n, a = len(act), sum(act)
    first = next((i for i, x in enumerate(act) if x), None)
    print(f"{os.path.basename(f)[:-6][:58]:58} {n:6} {a:6} {100 * a / max(1, n):5.0f}% {('-' if first is None else first):>7}")
EOF

if [[ "$PLAY" == "end" ]]; then for v in "${videos[@]}"; do play "$v"; done; fi
echo "== done: $OUT"
echo "   watch a video:  ffplay \"$OUT/<clip>_annotated.mp4\""
ls "$OUT"/*_annotated.mp4 2>/dev/null | sed 's/^/   /'
