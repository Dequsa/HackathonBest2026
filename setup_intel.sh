#!/usr/bin/env bash
# Check (and where possible fix) everything the Intel laptop needs, then pick the device split.
#
#   ./setup_intel.sh            # check + offer fixes (asks before anything that needs sudo)
#   ./setup_intel.sh --yes      # apply the fixes without asking
#   ./setup_intel.sh --no-smoke # skip the test run on one clip
#   ./setup_intel.sh --no-bench # skip the speed test of pipeline variants (queues, nireq, va pre-processing)
#
# Then: ./run_on_intel.sh       (uses the device split this script saved in .intel_devices)
#
# Checks: Ubuntu x86_64, Docker (installed, running, usable without sudo), Intel iGPU (/dev/dri)
# and NPU (/dev/accel, intel_vpu driver), group access, repo files (clips, models), the DL Streamer
# image, GStreamer elements and OpenVINO devices inside it, YOLO / CLIP / YAMNet compiled and run
# on GPU / NPU / CPU, a short run on one clip, and a video player for run_on_intel.sh.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
IMAGE="${IMAGE:-emergency-dls}"
YES=0
SMOKE=1
BENCH=1
SMOKE_OK=0
for a in "$@"; do
  case "$a" in
    --yes|-y) YES=1 ;;
    --no-smoke) SMOKE=0 ;;
    --no-bench) BENCH=0 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
  esac
done

PASS=0; WARN=0; FAIL=0; RELOGIN=0
ok()   { echo "  [ OK ] $*"; PASS=$((PASS + 1)); }
warn() { echo "  [WARN] $*"; WARN=$((WARN + 1)); }
bad()  { echo "  [FAIL] $*"; FAIL=$((FAIL + 1)); }
info() { echo "         $*"; }
ask()  {  # ask "question" -> 0 if yes
  [[ $YES -eq 1 ]] && return 0
  read -r -p "         $1 [y/N] " r </dev/tty || return 1
  [[ "$r" =~ ^[yYtT] ]]
}
section() { echo; echo "== $*"; }

# ---------------------------------------------------------------- system
section "System"
arch="$(uname -m)"
[[ "$arch" == "x86_64" ]] && ok "CPU architecture $arch" || bad "CPU architecture $arch (needs x86_64 Intel)"
if [[ -r /etc/os-release ]]; then
  . /etc/os-release
  [[ "${ID:-}" == "ubuntu" ]] && ok "OS $PRETTY_NAME" || warn "OS $PRETTY_NAME (tested on Ubuntu 22.04/24.04)"
fi
cpu="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ //')"
[[ -n "$cpu" ]] && info "CPU: $cpu"
grep -qi intel /proc/cpuinfo 2>/dev/null && ok "Intel CPU" || warn "not an Intel CPU: GPU/NPU stages will not work"
if command -v powerprofilesctl >/dev/null; then
  prof="$(powerprofilesctl get 2>/dev/null)"
  if [[ "$prof" == "performance" ]]; then
    ok "power profile performance"
  else
    warn "power profile '$prof': ~2x lower FPS than 'performance' on this laptop"
    if ask "Switch to performance now (powerprofilesctl set performance)?"; then
      powerprofilesctl set performance && ok "power profile performance"
    fi
  fi
fi
free_gb=$(df -Pk "$REPO" | awk 'NR==2 {printf "%d", $4/1024/1024}')
(( free_gb >= 15 )) && ok "free disk ${free_gb} GB" || warn "free disk ${free_gb} GB (image ~10 GB, keep 15+ GB)"

# ---------------------------------------------------------------- docker
section "Docker"
if ! command -v docker >/dev/null; then
  bad "docker not installed"
  if ask "Install Docker now (sudo apt install docker.io)?"; then
    sudo apt-get update && sudo apt-get install -y docker.io && sudo systemctl enable --now docker \
      && ok "docker installed" && FAIL=$((FAIL - 1))
  fi
fi
if command -v docker >/dev/null; then
  if ! systemctl is-active --quiet docker 2>/dev/null && ! docker info >/dev/null 2>&1; then
    warn "docker service not running"
    ask "Start it (sudo systemctl enable --now docker)?" && sudo systemctl enable --now docker
  fi
  if docker info >/dev/null 2>&1; then
    ok "docker works without sudo ($(docker --version | cut -d, -f1))"
  else
    bad "docker needs sudo: user $USER is not in the 'docker' group"
    if ask "Add $USER to the docker group (then log out and back in)?"; then
      sudo usermod -aG docker "$USER" && RELOGIN=1 && info "added; log out/in (or run: newgrp docker) and re-run this script"
    fi
  fi
fi

# ---------------------------------------------------------------- devices on the host
section "Intel iGPU / NPU on the host"
HAVE_GPU=0; HAVE_NPU=0
if ls /dev/dri/renderD* >/dev/null 2>&1; then
  HAVE_GPU=1; ok "iGPU render node: $(ls /dev/dri/renderD* | tr '\n' ' ')"
  drv="$(basename "$(readlink -f /sys/class/drm/renderD128/device/driver 2>/dev/null)" 2>/dev/null)"
  [[ -n "$drv" ]] && info "kernel driver: $drv"
else
  bad "no /dev/dri/renderD* (no Intel GPU driver): decode/YOLO/encode will fall back to CPU"
fi
if [[ -e /dev/accel/accel0 ]]; then
  HAVE_NPU=1; ok "NPU device: /dev/accel/accel0"
else
  if lsmod 2>/dev/null | grep -q intel_vpu; then
    warn "intel_vpu module loaded but no /dev/accel/accel0"
  else
    warn "no NPU (/dev/accel/accel0, intel_vpu driver): CLIP will run on the GPU instead"
    info "NPU driver: https://github.com/intel/linux-npu-driver/releases (Core Ultra only)"
  fi
fi
for dev in /dev/dri/renderD128 /dev/accel/accel0; do
  [[ -e "$dev" ]] || continue
  grp="$(stat -c %G "$dev")"
  if [[ -r "$dev" && -w "$dev" ]]; then
    ok "$USER can use $dev (group $grp)"
  else
    warn "$USER cannot open $dev (group $grp); the container gets access anyway via --group-add"
    if ask "Add $USER to group $grp for direct access?"; then sudo usermod -aG "$grp" "$USER" && RELOGIN=1; fi
  fi
done

# ---------------------------------------------------------------- repo files
section "Repo files"
n_clips=$(ls clips/*.mp4 2>/dev/null | wc -l)
(( n_clips > 0 )) && ok "$n_clips clips in clips/" || bad "no .mp4 files in clips/"
for f in models/yolo11n_int8_openvino_model/yolo11n.xml models/yolo11n_int8_openvino_model/yolo11n.bin \
         models/clip_b32/image_encoder.xml models/clip_b32/image_encoder.bin \
         models/clip_b32/text_embeds.npy models/clip_b32/labels.json \n         models/lightbar_int8_openvino_model/lightbar.xml config.yaml Dockerfile run.sh; do
  [[ -s "$f" ]] && ok "$f" || bad "missing $f (git pull / git lfs?)"
done
if [[ -s models/yamnet/yamnet.xml ]]; then
  ok "models/yamnet (siren from audio)"
else
  warn "models/yamnet missing: siren check off (optional; export with scripts/export_yamnet.py)"
fi
[[ -x run.sh && -x run_on_intel.sh ]] || { chmod +x run.sh run_on_intel.sh setup_intel.sh 2>/dev/null; info "made scripts executable"; }

# ---------------------------------------------------------------- image
section "DL Streamer image ($IMAGE)"
if ! docker info >/dev/null 2>&1; then
  bad "docker not usable: skipping image checks (fix Docker above, then re-run)"
else
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    ok "image present (rebuilt anyway so models/config match this checkout)"
  else
    info "building (first time: downloads ~10 GB, several minutes)"
  fi
  if ./run.sh --build >/tmp/emergency_build.log 2>&1; then
    ok "image built"
  else
    bad "image build failed: see /tmp/emergency_build.log"; tail -5 /tmp/emergency_build.log | sed 's/^/         | /'
  fi
fi

dev_opts=()
for dev in /dev/dri /dev/accel; do
  [[ -e "$dev" ]] || continue
  dev_opts+=(--device "$dev")
  for node in "$dev"/*; do dev_opts+=(--group-add "$(stat -c %g "$node")"); done
done
in_image() { docker run --rm "${dev_opts[@]}" --entrypoint bash "$IMAGE" -c "$1"; }

DET="CPU"; CLIP="CPU"; SIREN="CPU"; DECODE="cpu"; ENCODER="sw"
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
  section "Inside the container: GStreamer elements"
  for el in gvadetect gvapython gvafpscounter vah264dec vapostproc vah264enc avdec_h264 openh264enc mp4mux; do
    if in_image "gst-inspect-1.0 $el >/dev/null 2>&1"; then ok "$el"; else
      case "$el" in va*) warn "$el missing (needs the iGPU)";; *) bad "$el missing";; esac
    fi
  done
  in_image "python3 -c 'import cv2, numpy, yaml, openvino'" >/dev/null 2>&1 \
    && ok "python: cv2, numpy, yaml, openvino" || bad "python modules missing in the image"

  section "Inside the container: OpenVINO devices and our models"
  # Compile + run each model on each device; prints lines "RESULT <model> <device> <ok|fail> <ms>"
  results="$(in_image "cd /app && python3 - <<'PY'
import time, numpy as np, openvino as ov
c = ov.Core()
devs = c.available_devices
print('DEVICES', ' '.join(devs))
for d in devs:
    try: print('NAME', d, c.get_property(d, 'FULL_DEVICE_NAME'))
    except Exception: pass
models = {'yolo': 'models/yolo11n_int8_openvino_model/yolo11n.xml', 'clip': 'models/clip_b32/image_encoder.xml'}
import os
if os.path.exists('models/yamnet/yamnet.xml'): models['siren'] = 'models/yamnet/yamnet.xml'
if os.path.exists('models/lightbar_int8_openvino_model/lightbar.xml'): models['lightbar'] = 'models/lightbar_int8_openvino_model/lightbar.xml'
for name, xml in models.items():
    for d in ('GPU', 'NPU', 'CPU'):  # 'GPU' = default GPU even when listed as GPU.0, GPU.1
        if not any(x.split('.')[0] == d for x in devs): continue
        try:
            m = c.compile_model(xml, d)
            req = m.create_infer_request()
            x = {i.get_any_name(): np.zeros(list(i.get_shape()), dtype=np.float32) for i in m.inputs}
            req.infer(x)
            t = time.perf_counter()
            for _ in range(5): req.infer(x)
            print('RESULT', name, d, 'ok', round((time.perf_counter() - t) / 5 * 1000, 1))
        except Exception as e:
            print('RESULT', name, d, 'fail', str(e).splitlines()[0][:80] if str(e) else type(e).__name__)
PY" 2>&1)"
  devices="$(grep '^DEVICES' <<<"$results" | cut -d' ' -f2-)"
  [[ -n "$devices" ]] && ok "OpenVINO sees: $devices" || bad "OpenVINO device query failed"
  grep '^NAME' <<<"$results" | cut -d' ' -f2- | sed 's/^/         /'
  [[ " $devices " == *" GPU"* ]] || { [[ $HAVE_GPU -eq 1 ]] && warn "host has /dev/dri but OpenVINO sees no GPU in the container"; }
  [[ " $devices " == *" NPU"* ]] || { [[ $HAVE_NPU -eq 1 ]] && warn "host has /dev/accel but OpenVINO sees no NPU in the container"; }
  works() { grep -q "^RESULT $1 $2 ok" <<<"$results"; }
  ms() { grep "^RESULT $1 $2 ok" <<<"$results" | awk '{print $5}'; }
  for name in yolo clip lightbar siren; do
    grep -q "^RESULT $name " <<<"$results" || continue
    while read -r _ m d st rest; do
      [[ "$st" == ok ]] && ok "$m on $d: ${rest} ms/inference" || warn "$m on $d: fails ($rest)"
    done < <(grep "^RESULT $name " <<<"$results")
  done

  # Pick the split: YOLO on GPU if it works, CLIP on NPU (else GPU, else CPU), siren on CPU.
  works yolo GPU && DET="GPU"
  if works clip NPU; then CLIP="NPU"; elif works clip GPU; then CLIP="GPU"; fi
  DECODE="auto"  # decodebin3: uses the iGPU decoder when available (explicit va path hung)
  in_image "gst-inspect-1.0 vah264enc >/dev/null 2>&1" && [[ $DET == GPU ]] && ENCODER="vah264enc"
fi

section "Device split chosen"
info "decode=$DECODE  yolo=$DET  clip=$CLIP  siren=$SIREN  encode=$ENCODER  (flash logic: CPU)"
cat > .intel_devices <<EOF
# written by setup_intel.sh on $(date '+%Y-%m-%d %H:%M'); read by run_on_intel.sh
--decode $DECODE --detect-device $DET --clip-device $CLIP --siren-device $SIREN --encoder $ENCODER
EOF
ok "saved to .intel_devices (run_on_intel.sh uses it; delete the file to go back to --devices split)"

# ---------------------------------------------------------------- smoke run
if [[ $SMOKE -eq 1 ]] && docker image inspect "$IMAGE" >/dev/null 2>&1 && (( n_clips > 0 )); then
  section "Test run on the smallest clip"
  clip="$(ls -S clips/*.mp4 | tail -1)"
  info "$(basename "$clip")"
  rm -rf out/setup_check
  # shellcheck disable=SC2046
  if ./run.sh "$clip" --out out/setup_check $(grep -v '^#' .intel_devices) >out/setup_check.log 2>&1; then
    name="$(basename "${clip%.mp4}")"
    lines=$(wc -l < "out/setup_check/$name.jsonl" 2>/dev/null || echo 0)
    if [[ -s "out/setup_check/${name}_annotated.mp4" && $lines -gt 0 ]]; then
      fps=$(grep -o 'FpsCounter(overall[^)]*): total=[0-9.]*' out/setup_check.log | tail -1 | grep -o '[0-9.]*$')
      ok "video + $lines JSONL lines written, pipeline FPS ${fps:-?}"
      SMOKE_OK=1
      python3 - "out/setup_check/$name.jsonl" <<'PY' && ok "JSONL schema valid" || bad "JSONL schema errors"
import json, sys
bad = 0
for l in open(sys.argv[1], encoding="utf-8"):
    o = json.loads(l)
    if set(o) != {"emergency_active", "vehicles"} or (not o["emergency_active"] and o["vehicles"]):
        bad += 1
    for v in o["vehicles"]:
        if not (0 <= v["confidence"] <= 1 and len(v["box_2d"]) == 4):
            bad += 1
sys.exit(1 if bad else 0)
PY
    else
      bad "pipeline ran but wrote no video/JSONL: see out/setup_check.log"
    fi
  else
    bad "test run failed: see out/setup_check.log"; tail -8 out/setup_check.log | sed 's/^/         | /'
    info "try: ./run.sh $clip --devices cpu   (to tell a device problem from a code problem)"
  fi
fi

# ---------------------------------------------------------------- speed of pipeline variants
# Same detections in every variant (only threading / inference settings change); keep the fastest.
if [[ $BENCH -eq 1 && $SMOKE_OK -eq 1 ]]; then
  section "Speed test: pipeline variants on $(basename "$clip")"
  base_flags="$(grep -v '^#' .intel_devices | head -1)"
  fps_of() {  # last pipeline FPS reported by the callback (falls back to gvafpscounter)
    local f; f=$(grep -o 'pipeline [0-9.]* FPS' "$1" | tail -1 | grep -o '[0-9.]*')
    [[ -n "$f" ]] || f=$(grep -o 'FpsCounter(overall[^)]*): total=[0-9.]*' "$1" | tail -1 | grep -o '[0-9.]*$')
    echo "${f:-0}"
  }
  best_extra=""; best_fps=0
  for extra in "" "--no-queue" "--nireq 2" "--nireq 4" "--preproc va" "--nireq 2 --preproc va"; do
    log="out/bench_$(tr ' -' '__' <<<"${extra:-default}").log"
    # shellcheck disable=SC2086
    ./run.sh "$clip" --out out/bench $base_flags $extra >"$log" 2>&1
    f=$(fps_of "$log")
    printf '         %-26s %6s FPS\n' "${extra:-queues (default)}" "$f"
    if awk "BEGIN{exit !($f > $best_fps)}"; then best_fps=$f; best_extra="$extra"; fi
  done
  slowest_cb=$(grep -o 'total [0-9.]* ms/frame' out/setup_check.log | tail -1)
  [[ -n "$slowest_cb" ]] && info "Python callback: $slowest_cb (if ~1000/FPS, the CPU callback is the bottleneck)"
  if [[ -n "$best_extra" && "$best_extra" != "--no-queue" ]]; then
    sed -i "s|^--decode.*|$base_flags $best_extra|" .intel_devices
    ok "fastest: ${best_extra} (${best_fps} FPS), added to .intel_devices"
  else
    ok "fastest: default settings (${best_fps} FPS)"
  fi
  rm -rf out/bench
fi

# ---------------------------------------------------------------- player
section "Video player (to watch results)"
p=""; for c in mpv ffplay vlc; do command -v "$c" >/dev/null && { p="$c"; break; }; done
if [[ -n "$p" ]]; then ok "$p"; else
  warn "no mpv / ffplay / vlc: run_on_intel.sh can't show the videos"
  ask "Install mpv (sudo apt install mpv)?" && sudo apt-get install -y mpv && ok "mpv installed"
fi
[[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && ok "display available" || warn "no DISPLAY (ssh?): videos are saved but can't be shown here"

# ---------------------------------------------------------------- summary
section "Summary: $PASS ok, $WARN warnings, $FAIL failed"
[[ $RELOGIN -eq 1 ]] && echo "  Group membership changed: log out and back in (or reboot), then run ./setup_intel.sh again."
if (( FAIL == 0 )); then
  echo "  Ready. Next:  ./run_on_intel.sh"
else
  echo "  Fix the [FAIL] items above and run ./setup_intel.sh again."
fi
exit $(( FAIL > 0 ))
