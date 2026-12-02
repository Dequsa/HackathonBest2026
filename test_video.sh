#!/usr/bin/env bash
# Intel laptop: pull the latest code, run clips/test_video.mp4 through DL Streamer, print the result.
#
#   ./test_video.sh            # pull + run + summary
#   ./test_video.sh --play     # ... and play the annotated video
#   ./test_video.sh other.mp4  # another clip from clips/
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

CLIP="test_video.mp4"; extra=()
for a in "$@"; do case "$a" in *.mp4) CLIP="$a" ;; *) extra+=("$a") ;; esac; done

echo "== git pull"
git pull --ff-only || { echo "git pull failed: commit or stash local changes first" >&2; exit 1; }
git log --oneline -1

OUT="out/test_$(date +%Y%m%d_%H%M%S)"
# Siren from audio (YAMNet) on, and siren heard + CLIP 'high' raises the alert even before
# the flashing is confirmed (siren.clip_high_alert); red lamps judged on redness.
./run_one.sh "$CLIP" --out "$OUT" \
  --set siren.enabled=true --set audio.enabled=true --set siren.clip_high_alert=true \
  --set flash.red_chroma_contrast_min=40 "${extra[@]}" || exit 1

name="$(basename "${CLIP%.mp4}")"
echo
echo "== $name"
grep -h -E "siren:|lightbar model|devices:" "$OUT/$name.log" 2>/dev/null | head -4
grep -o 'pipeline [0-9.]* FPS' "$OUT/$name.log" 2>/dev/null | tail -1
python3 - "$OUT/$name.jsonl" <<'PY'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])]
fps = 29.97
al = [i for i, r in enumerate(recs) if r["emergency_active"]]
segs = []
for i in al:
    if segs and i - segs[-1][1] <= 15: segs[-1][1] = i
    else: segs.append([i, i])
print(f"frames {len(recs)}, alert frames {len(al)}")
print("first alert:", f"frame {al[0]} ({al[0] / fps:.2f} s)" if al else "none")
print("alert segments (frames):", segs)
PY
echo "video: $OUT/${name}_annotated.mp4"
