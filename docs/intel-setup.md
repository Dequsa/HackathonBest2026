# Intel box setup: DL Streamer on the presentation laptop

**Machine** (see [STACK (1).md](<../STACK (1).md>)): HP EliteBook 840 G11 · Core Ultra 7 165U · 32 GB · **Ubuntu 26.04** · OpenVINO already sees `CPU, GPU, NPU`.

The drivers already work, so the goal is to **add DL Streamer without touching them**.

> **Rules for this laptop**
> - **No `apt upgrade`** (team rule).
> - **Don't run Intel's `DLS_install_prerequisites.sh`** here. It installs/replaces GPU, NPU and media driver packages, and the current ones already work.
> - Intel's DL Streamer APT packages (2026.2) are published for **Ubuntu 22 and 24 only**, so on 26.04 use the **Docker image**. The container has its own user-space libraries and only needs the host's kernel drivers via `/dev/dri` (GPU) and `/dev/accel` (NPU).

---

## 0. Confirm the baseline (read-only)

```bash
lsb_release -ds; uname -r
ls -l /dev/dri /dev/accel            # renderD128 (GPU) and accel0 (NPU)
groups                               # should include render (and video)
source ~/bcm-venv/bin/activate
python -c "import openvino as ov; print(ov.Core().available_devices)"   # ['CPU', 'GPU', 'NPU']
```

If any of these fail, stop and sort it out before going further.

## 1. Docker

```bash
docker --version || echo "Docker not installed"
```

If it's missing, install **only Docker** (this is `apt install`, not `apt upgrade`; check that the package list apt shows doesn't include GPU/NPU/media driver packages before confirming):

```bash
sudo apt install docker.io
sudo usermod -aG docker $USER    # then log out and back in
```

## 2. DL Streamer image

```bash
cd ~/HackathonBest2026
./run.sh --build        # intel/dlstreamer:2026.2.0-ubuntu24 + PyYAML + our models/ (Dockerfile)
```

**Check the devices inside it** (`run.sh` passes `/dev/dri` and `/dev/accel` and their groups automatically; for a shell do the same by hand):

```bash
docker run --rm -it --entrypoint bash \
  --device /dev/dri --device /dev/accel \
  --group-add $(stat -c %g /dev/dri/renderD128) --group-add $(stat -c %g /dev/accel/accel0) \
  emergency-dls
# inside:
python3 -c "import openvino as ov; print(ov.Core().available_devices)"   # want GPU and NPU
gst-inspect-1.0 vah264enc | head -3                                       # hardware encoder
gst-inspect-1.0 vapostproc | head -3                                      # GPU colour conversion
```

## 3. Run the pipeline

`clips/` is git-ignored, so copy test videos onto the laptop first (e.g. `scp -r clips user@laptop:~/HackathonBest2026/` or a USB stick). Set `detector.device: GPU` in `config.yaml` (mounted into the container, no rebuild needed), then:

```bash
./run.sh clips/test1.mp4 --print   # the gst-launch-1.0 command it will run
./run.sh clips/test1.mp4           # -> out/test1_annotated.mp4 + out/test1.jsonl
```

It prints `dls: detector GPU, tracker kalman, encoder vah264enc`, siren on/off events, gvafpscounter FPS and a summary (`frames=… alert_frames=… first_alert_frame=…`). If the encoder says `openh264enc`, the iGPU isn't visible in the container (see Troubleshooting). DL Streamer options are in the `dls:` section of `config.yaml` (e.g. `tracker: gvatrack`, `pre_process_backend: va-surface-sharing`).

## 4. Dev runner and profiler on the host (no Docker)

These use plain OpenVINO and already work with the existing setup:

```bash
cd ~/HackathonBest2026
uv sync                     # project .venv; same OpenVINO 2026.5.0 as STACK.md
uv run pytest -q            # expect 13 passed
uv run python scripts/profile_pipeline.py clips/test1.mp4 --device GPU --interval 1
uv run python scripts/profile_pipeline.py clips/test1.mp4 --device NPU --interval 1
uv run python scripts/profile_pipeline.py clips/test1.mp4 --device GPU --interval 3
```

[BENCHMARKS.md](../BENCHMARKS.md) measures the detector alone (`benchmark_app`: GPU ~5 ms). The profiler shows the **whole pipeline** (decode, inference, flash logic, encode), which is what the FPS overlay must report.

## Troubleshooting

| Symptom | Check |
|---|---|
| Container sees only `CPU` | Both `--device` flags passed? `--group-add` IDs match `stat -c %g` of `/dev/dri/renderD128` and `/dev/accel/accel0`? |
| `vah264enc` missing in container | `vainfo` inside the container; `ls /dev/dri` inside the container |
| `gvapython` import errors | Rebuild the image (`./run.sh --build`); `src/` is mounted from the repo, so check you're in the repo root |
| "Model quantization runtime … does not match" warning | The INT8 YOLO was quantised with OpenVINO 2026.5, the image has 2026.2. Usually harmless; if detections look off, point `detector.model_xml` at the FP16 model (`models/yolo11n_openvino_model/yolo11n.xml`) |
| `gvadetect` gives no/odd detections with our YOLO IR | Compare against Intel's own model: `MODELS_PATH=/work/models_intel /opt/intel/dlstreamer/samples/download_public_models.sh yolo11s coco128` |
| Container approach fails entirely | Ask the team before trying a native install: on 26.04 it isn't covered by Intel's 2026.2 guide and could disturb the working drivers |

---

## Appendix: fresh Ubuntu 24.04 machine (native install)

Only for a **different**, freshly installed 24.04 machine, not the presentation laptop. Steps from Intel's 2026.2 guide:

```bash
# GPU / NPU / media drivers
mkdir -p ~/intel/dlstreamer_gst && cd ~/intel/dlstreamer_gst
wget -O DLS_install_prerequisites.sh https://raw.githubusercontent.com/open-edge-platform/dlstreamer/v2026.2.0/scripts/DLS_install_prerequisites.sh
chmod +x DLS_install_prerequisites.sh && ./DLS_install_prerequisites.sh
sudo usermod -aG render,video $USER && sudo reboot

# Intel APT repos (Ubuntu 24)
sudo -E wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | gpg --dearmor | sudo tee /usr/share/keyrings/intel-gpg-archive-keyring.gpg > /dev/null
sudo -E wget -O- https://apt.repos.intel.com/edgeai/dlstreamer/GPG-PUB-KEY-INTEL-DLS.gpg | sudo tee /usr/share/keyrings/dls-archive-keyring.gpg > /dev/null
echo "deb [signed-by=/usr/share/keyrings/dls-archive-keyring.gpg] https://apt.repos.intel.com/edgeai/dlstreamer/ubuntu24 ubuntu24 main" | sudo tee /etc/apt/sources.list.d/intel-dlstreamer.list
echo "deb [signed-by=/usr/share/keyrings/intel-gpg-archive-keyring.gpg] https://apt.repos.intel.com/openvino ubuntu24 main" | sudo tee /etc/apt/sources.list.d/intel-openvino.list

# DL Streamer (pulls in OpenVINO + GStreamer)
sudo apt update && sudo apt-get install -y intel-dlstreamer
```

Then copy the Ubuntu 24 `export` block from **Step 5 of Intel's guide** into `~/.bashrc`, and check with `gst-inspect-1.0 gvadetect`. `gvapython` runs on the system Python, so install `python3-numpy python3-opencv python3-yaml python3-gi` via apt.

## Sources

- [DL Streamer install guide, Ubuntu (2026.2)](https://docs.openedgeplatform.intel.com/2026.2/edge-ai-libraries/dlstreamer/install/install_guide_ubuntu.html)
- [DL Streamer advanced install (Python deps)](https://docs.openedgeplatform.intel.com/2026.2/edge-ai-libraries/dlstreamer/dev_guide/advanced_install/advanced_install_guide_compilation.html)
- [Intel client GPU drivers](https://dgpu-docs.intel.com/driver/client/overview.html)
- [Intel Linux NPU driver releases](https://github.com/intel/linux-npu-driver/releases)
