# Stack

**Laptop prezentacyjny:** HP EliteBook 840 G11 · Core Ultra 7 165U · 32 GB RAM · Ubuntu 26.04 · OpenVINO widzi `CPU, GPU, NPU`

## Instalacja

**Ubuntu:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
uv venv --python 3.12 ~/bcm-venv
source ~/bcm-venv/bin/activate
uv pip install openvino==2026.5.0 ultralytics==8.4.224 opencv-python numpy
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
# zamknij i otwórz PowerShell ponownie
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install openvino==2026.5.0 ultralytics==8.4.224 opencv-python numpy
```

**Test:**
```bash
python -c "import openvino as ov; print(ov.Core().available_devices)"
```

W każdym nowym terminalu najpierw aktywuj środowisko (`source ~/bcm-venv/bin/activate` albo `.\.venv\Scripts\Activate.ps1`).

## Zasady

- U siebie rozwijasz na `--device CPU`. GPU/NPU testujemy tylko na laptopie prezentacyjnym.
- Wszystkie modele przez **OpenVINO**. PyTorch tylko do trenowania (na Gigabyte z CUDA).
- Na laptopie prezentacyjnym **nie robić `apt upgrade`**.
