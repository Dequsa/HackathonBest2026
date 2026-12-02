#!/usr/bin/env bash
# Speed test on the Intel laptop: an older commit vs now, same Docker image, same devices
# (.intel_devices), same clips. Also checks whether the outputs (JSONL) are identical.
# Default "old" = 3ff836b, the last commit before the video HUD (src/output/hud.py): the HUD only
# draws, so the JSONL must stay SAME and the FPS column shows what the overlay costs.
#
#   ./bench_intel.sh                    # 5 clips (3 x 720p, 2 x 360p) x 2 rounds, ~8-12 min; photo the table
#   ./bench_intel.sh --old d48d9f5      # other "before" commit (d48d9f5 = before the FPS work;
#                                       #  its JSONL differs: thresholds were tuned since)
#   ./bench_intel.sh --rounds 1         # quicker
#   ./bench_intel.sh clips/a.mp4 ...    # other clips
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
OLD="3ff836b"   # last commit before the video HUD (same decisions as now)
ROUNDS=2
clips=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --old) OLD="$2"; shift 2 ;;
    --rounds) ROUNDS="$2"; shift 2 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) clips+=("$1"); shift ;;
  esac
done
[[ ${#clips[@]} -gt 0 ]] || clips=(clips/pos_uk_police_night.mp4 clips/pos_uk_catford_police.mp4 clips/pos_pl_koszalin_ambulance.mp4
  clips/pos_uk_catford_police_360p.mp4 clips/pos_pl_koszalin_ambulance_360p.mp4)  # 360p: same clips, lighter (FPS contrast)

# Laptop power mode: "performance" roughly doubled FPS on the Intel laptop (17 -> ~32) with the
# same results; the Python callback runs on one core and suffers most from power saving.
if command -v powerprofilesctl >/dev/null && [[ "$(powerprofilesctl get 2>/dev/null)" != "performance" ]]; then
  powerprofilesctl set performance 2>/dev/null && echo "== power profile set to performance"     || echo "== power profile is $(powerprofilesctl get); run: powerprofilesctl set performance"
fi
flags=()
[[ -s .intel_devices ]] && read -r -a flags < <(grep -v '^#' .intel_devices | head -1)
[[ ${#flags[@]} -gt 0 ]] || flags=(--devices split)

OLD_DIR="$REPO/out/bench_old_code"
if [[ ! -d "$OLD_DIR" ]]; then
  git worktree add -f "$OLD_DIR" "$OLD" >/dev/null 2>&1 || { echo "cannot check out $OLD (git fetch first?)"; exit 1; }
fi
git -C "$OLD_DIR" checkout -q "$OLD" 2>/dev/null
OUT="$REPO/out/bench_$(date +%Y%m%d_%H%M)"
mkdir -p "$OUT"

# Each run: pipeline FPS (callback's last report) and mean callback ms/frame.
measure() {  # measure <code dir> <clip> <out dir> -> "fps ms"
  local dir="$1" clip="$2" out="$3" log
  mkdir -p "$out"
  log="$out/$(basename "${clip%.mp4}").log"
  (cd "$dir" && ./run.sh "$REPO/$clip" --out "$out" "${flags[@]}") >"$log" 2>&1
  local fps ms
  fps=$(grep -o 'pipeline [0-9.]* FPS' "$log" | tail -1 | grep -o '[0-9.]*')
  ms=$(grep -o 'total [0-9.]* ms/frame' "$log" | grep -o '[0-9.]*' | awk '{s+=$1; n++} END {if (n) printf "%.1f", s/n}')
  echo "${fps:-0} ${ms:-?}"
}

echo "== old: $OLD   new: $(git rev-parse --short HEAD)   devices: ${flags[*]}"
rows=()
for clip in "${clips[@]}"; do
  name="$(basename "${clip%.mp4}")"
  of=0; nf=0; om=0; nm=0
  for r in $(seq 1 "$ROUNDS"); do   # alternate old/new so heat and background load hit both
    read -r f m < <(measure "$OLD_DIR" "$clip" "$OUT/old_r$r"); of=$(awk "BEGIN{print $of+$f}"); om=$(awk "BEGIN{print $om+${m/\?/0}}")
    read -r f m < <(measure "$REPO" "$clip" "$OUT/new_r$r"); nf=$(awk "BEGIN{print $nf+$f}"); nm=$(awk "BEGIN{print $nm+${m/\?/0}}")
    echo "   $name round $r done"
  done
  same="SAME"
  cmp -s "$OUT/old_r1/$name.jsonl" "$OUT/new_r1/$name.jsonl" || same="DIFF"
  [[ -s "$OUT/new_r1/$name.jsonl" ]] || same="no output"
  # GPU/NPU inference may itself vary run to run: compare new vs new as the reference
  if [[ $ROUNDS -ge 2 && "$same" == "DIFF" ]]; then
    cmp -s "$OUT/new_r1/$name.jsonl" "$OUT/new_r2/$name.jsonl" && same="DIFF!" || same="DIFF (new vs new too)"
  fi
  rows+=("$(awk -v n="$name" -v of="$of" -v nf="$nf" -v om="$om" -v nm="$nm" -v R="$ROUNDS" -v s="$same" 'BEGIN{
    of/=R; nf/=R; om/=R; nm/=R;
    printf "%-28s %6.1f %6.1f %+5.0f%%   %6.1f %6.1f %+5.0f%%   %s", substr(n,1,28), of, nf, (of>0?(nf/of-1)*100:0), om, nm, (om>0?(nm/om-1)*100:0), s}')")
done

{
  echo
  echo "== SPEED TEST  old $OLD -> new $(git rev-parse --short HEAD)  ($ROUNDS rounds, $(date '+%H:%M'))"
  printf "%-28s %6s %6s %6s   %6s %6s %6s   %s\n" "clip" "FPS" "FPS" "" "cb ms" "cb ms" "" "JSONL"
  printf "%-28s %6s %6s %6s   %6s %6s %6s   %s\n" "" "old" "new" "diff" "old" "new" "diff" "old=new"
  for r in "${rows[@]}"; do echo "$r"; done
  echo "devices: ${flags[*]}"
  echo "FPS = whole pipeline (callback report), cb ms = Python callback per frame (lower is better)"
  echo "JSONL: SAME = identical alerts/boxes; 'DIFF (new vs new too)' = GPU/NPU run-to-run noise, not the code"
} | tee "$OUT/result.txt"
echo "(saved in $OUT/result.txt)"
