#!/usr/bin/env bash
# Run the DL Streamer pipeline in Docker on one video.
#
#   ./run.sh path/to/clip.mp4                 # -> out/<clip>_annotated.mp4 + out/<clip>.jsonl
#   ./run.sh path/to/clip.mp4 --out results/  # other output folder
#   ./run.sh --build                          # (re)build the image only
#   ./run.sh clip.mp4 --print                 # show the equivalent gst-launch command
#   ./run.sh --ui                             # live web UI on http://localhost:8765: pick a clip,
#                                             #   watch it play in real time with the detections
#   ./run.sh --ui --clips other/ --port 9000  # other clip folder / port; more: --devices gpu,
#                                             #   --runner-args "--clip-device GPU" (src/ui/server.py)
#
# The image is built on first use. config.yaml and src/ are mounted from this repo, so edits
# take effect without a rebuild; rebuild (--build) after changing models/.
# On Linux the Intel iGPU (/dev/dri) and NPU (/dev/accel) are passed through when present.
# On a Mac the image runs under x86 emulation: CPU only and slow, fine for checking it works.
set -euo pipefail

IMAGE="${IMAGE:-emergency-dls}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

build() { docker build --platform linux/amd64 -t "$IMAGE" "$REPO"; }

if [[ "${1:-}" == "--build" ]]; then build; exit 0; fi
if [[ $# -lt 1 || ( "$1" == -* && "$1" != "--ui" ) ]]; then sed -n '2,17p' "$0"; exit 1; fi

device_opts() {  # Linux: run as the user, pass the Intel iGPU (/dev/dri) and NPU (/dev/accel) through
  [[ "$(uname -s)" == "Linux" ]] || return 0
  opts+=(--user "$(id -u):$(id -g)")
  for dev in /dev/dri /dev/accel; do
    [[ -e "$dev" ]] || continue
    opts+=(--device "$dev")
    for node in "$dev"/*; do opts+=(--group-add "$(stat -c %g "$node")"); done
  done
}

if [[ "$1" == "--ui" ]]; then  # live web UI (src/ui/server.py) running the DL Streamer pipeline
  shift
  clips="$REPO/clips"; out="out/live"; port=8765; args=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --clips) clips="$2"; shift 2 ;;
      --out) out="$2"; shift 2 ;;
      --port) port="$2"; shift 2 ;;
      *) args+=("$1"); shift ;;
    esac
  done
  [[ -d "$clips" ]] || { echo "No such clip folder: $clips" >&2; exit 1; }
  mkdir -p "$out"
  clips_dir="$(cd "$clips" && pwd)"; out_dir="$(cd "$out" && pwd)"
  docker image inspect "$IMAGE" >/dev/null 2>&1 || build
  opts=(--rm --init --platform linux/amd64 -p "$port:8765"
        -v "$clips_dir:/clips:ro" -v "$out_dir:/output"
        -v "$REPO/config.yaml:/app/config.yaml:ro" -v "$REPO/src:/app/src:ro")
  [[ -t 0 ]] && opts+=(-it)
  device_opts
  echo "live UI: open http://localhost:$port   (Ctrl+C stops)   outputs in: $out_dir"
  exec docker run "${opts[@]}" --entrypoint python3 "$IMAGE" -m src.ui.server \
    --host 0.0.0.0 --port 8765 --clips /clips --out /output ${args[@]+"${args[@]}"}
fi

video="$1"; shift
[[ -f "$video" ]] || { echo "No such file: $video" >&2; exit 1; }
video_abs="$(cd "$(dirname "$video")" && pwd)/$(basename "$video")"
stem="$(basename "${video%.*}")"

out="out"
args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) out="$2"; shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
mkdir -p "$out"
out_dir="$(cd "$out" && pwd)"

docker image inspect "$IMAGE" >/dev/null 2>&1 || build

# The clip goes in as /input/clip.mp4 and the outputs are renamed back afterwards: names with
# spaces or "!" ("FASTEST AMBULANCE EVER!.mp4") break the gst-launch pipeline string.
opts=(--rm --platform linux/amd64
      -v "$video_abs:/input/clip.mp4:ro" -v "$out_dir:/output"
      -v "$REPO/config.yaml:/app/config.yaml:ro" -v "$REPO/src:/app/src:ro")
device_opts

# GStreamer tracing for profiling (profile_intel.sh sets these): pass them into the container
for v in GST_TRACERS GST_DEBUG GST_DEBUG_FILE; do
  if [[ -n "${!v:-}" ]]; then opts+=(-e "$v=${!v}"); fi
done
rm -f "$out_dir/clip_annotated.mp4" "$out_dir/clip.jsonl"
rc=0
docker run "${opts[@]}" "$IMAGE" /input/clip.mp4 --out /output ${args[@]+"${args[@]}"} || rc=$?
for f in clip_annotated.mp4:"${stem}_annotated.mp4" clip.jsonl:"${stem}.jsonl"; do
  src="$out_dir/${f%%:*}"; dst="$out_dir/${f#*:}"
  [[ -e "$src" ]] && mv -f "$src" "$dst"
done
echo "outputs in: $out_dir/${stem}_annotated.mp4, ${stem}.jsonl"
exit $rc
