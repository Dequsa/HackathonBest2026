#!/usr/bin/env bash
# Run the DL Streamer pipeline in Docker on one video.
#
#   ./run.sh path/to/clip.mp4                 # -> out/<clip>_annotated.mp4 + out/<clip>.jsonl
#   ./run.sh path/to/clip.mp4 --out results/  # other output folder
#   ./run.sh --build                          # (re)build the image only
#   ./run.sh clip.mp4 --print                 # show the equivalent gst-launch command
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
if [[ $# -lt 1 || "$1" == -* ]]; then sed -n '2,13p' "$0"; exit 1; fi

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
if [[ "$(uname -s)" == "Linux" ]]; then
  opts+=(--user "$(id -u):$(id -g)")
  for dev in /dev/dri /dev/accel; do
    [[ -e "$dev" ]] || continue
    opts+=(--device "$dev")
    for node in "$dev"/*; do opts+=(--group-add "$(stat -c %g "$node")"); done
  done
fi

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
