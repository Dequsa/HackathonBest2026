#!/usr/bin/env bash
# One video through the DL Streamer pipeline on the Intel laptop, work split over GPU / NPU / CPU.
#
#   ./run_one.sh filename.mp4                 # looks in clips/ if the name alone isn't found
#   ./run_one.sh path/to/any/video.mp4
#   ./run_one.sh filename.mp4 --play          # play the annotated video when done
#   ./run_one.sh filename.mp4 --devices gpu   # presets: split (default) | gpu | cpu | config
#   ./run_one.sh filename.mp4 --clip-device GPU --out results/   # any src/runners/dls.py flag
#   ./run_one.sh filename.mp4 --build         # rebuild the Docker image first (after model changes)
#
# Devices (same as run_on_intel.sh): explicit --devices > the split saved by ./setup_intel.sh
# (.intel_devices) > the "split" preset: decode + YOLO + encode on the iGPU, CLIP on the NPU,
# siren + flash logic on the CPU. Without an iGPU (/dev/dri) it falls back to --devices cpu.
# Results: out/one_<date>/<name>_annotated.mp4, <name>.jsonl and <name>.log.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
IMAGE="${IMAGE:-emergency-dls}"
OUT="out/one_$(date +%Y%m%d_%H%M%S)"
PLAY=0
BUILD=0
DEVICES=""
video=""
flags=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --play) PLAY=1; shift ;;
    --build) BUILD=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    --devices) DEVICES="$2"; shift 2 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    --*) flags+=("$1"); if [[ $# -gt 1 && "$2" != --* ]]; then flags+=("$2"); shift; fi; shift ;;
    *) [[ -z "$video" ]] || { echo "only one video at a time (use run_on_intel.sh for several)" >&2; exit 1; }
       video="$1"; shift ;;
  esac
done

[[ -n "$video" ]] || { sed -n '2,15p' "$0"; exit 1; }
if [[ ! -f "$video" && -f "clips/$video" ]]; then video="clips/$video"; fi
[[ -f "$video" ]] || { echo "No such video: $video (also looked in clips/)" >&2; exit 1; }
command -v docker >/dev/null || { echo "docker not found: install Docker first" >&2; exit 1; }
name="$(basename "${video%.*}")"

echo "== Intel devices on this machine"
has_gpu=0
[[ -e /dev/dri ]] && { has_gpu=1; echo "   iGPU: $(ls /dev/dri | tr '\n' ' ')"; } || echo "   iGPU: /dev/dri missing"
[[ -e /dev/accel ]] && echo "   NPU:  $(ls /dev/accel | tr '\n' ' ')" || echo "   NPU:  /dev/accel missing (CLIP needs --clip-device GPU or CPU)"

# Device flags: explicit --devices > split saved by setup_intel.sh > the "split" preset
dev_flags=()
if [[ -n "$DEVICES" ]]; then
  dev_flags=(--devices "$DEVICES")
elif [[ -s .intel_devices ]]; then
  read -r -a dev_flags < <(grep -v '^#' .intel_devices | head -1)
elif [[ $has_gpu -eq 1 ]]; then
  dev_flags=(--devices split)
else
  echo "   no iGPU: using --devices cpu (pass --devices to override)"
  dev_flags=(--devices cpu)
fi

if [[ $BUILD -eq 1 ]] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "== building image $IMAGE"
  ./run.sh --build || exit 1
fi

mkdir -p "$OUT"
log="$OUT/$name.log"
echo "== $video -> $OUT  (${dev_flags[*]} ${flags[*]-})"
start=$(date +%s)
./run.sh "$video" --out "$OUT" "${dev_flags[@]}" ${flags[@]+"${flags[@]}"} 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
secs=$(( $(date +%s) - start ))

fps=$(grep -o 'pipeline [0-9.]* FPS' "$log" | tail -1 | grep -o '[0-9.]*')
[[ -n "$fps" ]] || fps=$(grep -o 'FpsCounter(overall[^)]*): total=[0-9.]*' "$log" | tail -1 | grep -o '[0-9.]*$')
echo
echo "== $name: exit=$rc  ${secs}s  pipeline FPS=${fps:-?}"
jsonl="$OUT/$name.jsonl"
if [[ -s "$jsonl" ]]; then
  python3 - "$jsonl" "$video" <<'EOF'
import json, subprocess, sys
jsonl, video = sys.argv[1], sys.argv[2]
act = [json.loads(l).get("emergency_active", False) for l in open(jsonl, encoding="utf-8") if l.strip()]
n, a = len(act), sum(act)
first = next((i for i, x in enumerate(act) if x), None)
try:
    rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=r_frame_rate",
                           "-of", "csv=p=0", video], capture_output=True, text=True).stdout.strip()
    num, den = (rate.split("/") + ["1"])[:2]
    fps = float(num) / float(den)
except Exception:
    fps = 0.0
when = "" if first is None or not fps else f" ({first / fps:.2f} s)"
print(f"   frames {n}, alert frames {a} ({100 * a / max(1, n):.0f}%), first alert frame "
      f"{'-' if first is None else first}{when}")
EOF
fi
video_out="$OUT/${name}_annotated.mp4"
[[ -s "$video_out" ]] && echo "   video: $video_out" || echo "   no video written; see $log"
echo "   jsonl: $jsonl"
echo "   log:   $log"

if [[ $PLAY -eq 1 && -s "$video_out" ]]; then
  for p in mpv ffplay vlc gst-play-1.0 xdg-open open; do
    command -v "$p" >/dev/null || continue
    case "$p" in
      mpv) mpv --really-quiet "$video_out" ;;
      ffplay) ffplay -autoexit -loglevel error "$video_out" ;;
      vlc) vlc --play-and-exit "$video_out" 2>/dev/null ;;
      *) "$p" "$video_out" ;;
    esac
    break
  done
fi
exit "$rc"
