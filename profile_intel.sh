#!/usr/bin/env bash
# Where does the Intel laptop lose FPS? Runs one clip through a matrix of pipeline variants
# (va rows: the explicit iGPU decoder, slower and once hung on the 165U; kept for comparison)
# (same code, different settings) and a GStreamer per-element latency trace. One table to photograph.
#
#   ./profile_intel.sh                                  # clips/pos_uk_police_night.mp4, ~5-8 min
#   ./profile_intel.sh clips/pos_pl_koszalin_ambulance.mp4
#
# Columns: FPS of the whole pipeline (gvafpscounter), mean Python callback ms/frame split into
# prep / decide / draw, and whether the alerts (JSONL) equal the reference run.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
CLIP="${1:-clips/pos_uk_police_night.mp4}"
NAME="$(basename "${CLIP%.mp4}")"
OUT="$REPO/out/profile_$(date +%Y%m%d_%H%M)"
mkdir -p "$OUT"

BASE=(--detect-device GPU --clip-device NPU --lightbar-device NPU --siren-device CPU)
VA=(--decode va --nireq 2 --preproc va)
# name | flags (on top of BASE)
variants=(
  "ref decodebin3|--decode auto --encoder vah264enc"
  "  no JSON bar|--decode auto --encoder vah264enc --set output.show_json=false"
  "  no lightbar|--decode auto --encoder vah264enc --set lightbar.enabled=false"
  "  no encode|--decode auto --encoder none"
  "  no callback|--decode auto --encoder none --no-callback"
  "va decode|--decode va --encoder vah264enc"
  "va+nireq2+preva|${VA[*]} --encoder vah264enc"
  "  no encode|${VA[*]} --encoder none"
  "  no callback|${VA[*]} --encoder none --no-callback"
  "cpu decode|--decode cpu --encoder vah264enc"
)

fps_of() {
  local f
  f=$(grep -o 'FpsCounter(overall[^)]*): total=[0-9.]*' "$1" | tail -1 | grep -o '[0-9.]*$')
  [[ -n "$f" ]] || f=$(grep -o 'total=[0-9.]* fps' "$1" | tail -1 | grep -o '[0-9.]*' | head -1)
  echo "${f:-0}"
}
cb_of() {  # mean prep / decide / draw ms per frame from the callback's reports
  grep -o 'prep [0-9.]* ms  decide [0-9.]* ms  draw+json [0-9.]* ms' "$1" \
    | awk '{p+=$2; d+=$5; w+=$8; n++} END {if (n) printf "%5.1f %6.1f %5.1f", p/n, d/n, w/n; else printf "%5s %6s %5s", "-", "-", "-"}'
}

echo "== $NAME  $(nproc) CPUs  power: $(powerprofilesctl get 2>/dev/null || cat /sys/firmware/acpi/platform_profile 2>/dev/null || echo ?)  governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo ?)"
rows=()
i=0
for v in "${variants[@]}"; do
  i=$((i + 1))
  label="${v%%|*}"; read -r -a extra <<<"${v#*|}"
  dir="$OUT/v$i"
  start=$(date +%s.%N)
  ./run.sh "$CLIP" --out "$dir" "${BASE[@]}" "${extra[@]}" >"$dir.log" 2>&1
  rc=$?
  wall=$(awk "BEGIN{printf \"%.1f\", $(date +%s.%N) - $start}")
  same="-"
  if [[ -s "$dir/$NAME.jsonl" ]]; then
    if [[ $i -eq 1 ]]; then same="ref"
    elif cmp -s "$OUT/v1/$NAME.jsonl" "$dir/$NAME.jsonl"; then same="SAME"
    else same="DIFF $(diff <(cat "$OUT/v1/$NAME.jsonl") "$dir/$NAME.jsonl" | grep -c '^>') lines"; fi
  fi
  [[ $rc -eq 0 ]] || same="FAILED (see v$i.log)"
  rows+=("$(printf "%2d %-18s %6.1f  %s  %6ss  %s" "$i" "$label" "$(fps_of "$dir.log")" "$(cb_of "$dir.log")" "$wall" "$same")")
  echo "   [$i/${#variants[@]}] $label done"
done

echo "   [trace] per-element latency (reference settings)"
GST_TRACERS="latency(flags=element)" GST_DEBUG="GST_TRACER:7" \
  ./run.sh "$CLIP" --out "$OUT/trace" "${BASE[@]}" --decode auto --encoder vah264enc >"$OUT/trace.log" 2>&1

{
  echo
  echo "== PROFILE $NAME  ($(git rev-parse --short HEAD), $(date '+%H:%M'))"
  echo " # variant              FPS   prep decide  draw    wall  alerts vs ref"
  for r in "${rows[@]}"; do echo "$r"; done
  echo "-- time per element, ms per buffer (GStreamer latency tracer, ref settings; queues = waiting):"
  python3 - "$OUT/trace.log" <<'PY'
import re, sys, collections
tot, cnt = collections.defaultdict(float), collections.Counter()
for line in open(sys.argv[1], errors="replace"):
    if "element-latency" not in line:
        continue
    m = re.search(r"element=\(string\)([^,]+).*?time=\(guint64\)(\d+)", line)
    if m:
        tot[m.group(1)] += int(m.group(2)) / 1e6
        cnt[m.group(1)] += 1
rows = sorted(((tot[k] / cnt[k], k, cnt[k]) for k in tot), reverse=True)
print("   " + "  ".join(f"{k}={ms:.1f}" for ms, k, n in rows[:10]) if rows else "   (no tracer output)")
PY
  echo "FPS: whole pipeline. prep/decide/draw: Python callback ms/frame. no callback = decode+YOLO ceiling."
} | tee "$OUT/result.txt"
echo "(saved in $OUT/result.txt)"
