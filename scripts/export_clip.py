"""Export the CLIP image encoder to OpenVINO IR and pre-compute the prompt embeddings.

    uv run --extra export python scripts/export_clip.py [--config config.yaml] [--fp16 | --fp32]

Writes into classifier.model_dir (default models/clip_b32/):
    image_encoder.xml/.bin  CLIP vision tower + projection, input [1, 3, 224, 224] -> [1, D]
    text_embeds.npy         L2-normalised embeddings of all prompts, shape (K, D)
    labels.json             prompts, which of them are "emergency", logit_scale, preprocessing

The text side is fixed, so it is encoded here once; at runtime only the image encoder runs
(OpenVINO + numpy, no torch/transformers). Re-run after editing the prompts in config.yaml.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--fp32", action="store_true", help="keep FP32 weights")
    p.add_argument("--fp16", action="store_true", help="FP16 weights (~176 MB) instead of INT8 (~88 MB)")
    a = p.parse_args()
    cfg = load_config(a.config).classifier

    import openvino as ov
    import torch
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

    model = CLIPModel.from_pretrained(cfg.hf_model).eval()
    tok = CLIPTokenizer.from_pretrained(cfg.hf_model)
    proc = CLIPImageProcessor.from_pretrained(cfg.hf_model)
    size = int(proc.crop_size["height"])

    class ImageEncoder(torch.nn.Module):
        def __init__(self, m: CLIPModel) -> None:
            super().__init__()
            self.vision, self.proj = m.vision_model, m.visual_projection

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.proj(self.vision(pixel_values=pixel_values).pooler_output)

    prompts = list(cfg.emergency_prompts) + list(cfg.other_prompts)
    with torch.no_grad():
        t = tok(prompts, padding=True, return_tensors="pt")
        text = model.text_projection(model.text_model(**t).pooler_output)
        text = torch.nn.functional.normalize(text, dim=-1).numpy().astype(np.float32)
        logit_scale = float(model.logit_scale.exp())
        ov_model = ov.convert_model(ImageEncoder(model), example_input=torch.zeros(1, 3, size, size),
                                    input=[1, 3, size, size])

    out = Path(cfg.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not (a.fp32 or a.fp16):
        # INT8 weights (NNCF, data-free): ~88 MB so the IR fits GitHub's 100 MB file limit
        # and can be committed; activations stay in float, p_emergency barely moves.
        import nncf

        ov_model = nncf.compress_weights(ov_model)
    ov.save_model(ov_model, str(out / "image_encoder.xml"), compress_to_fp16=a.fp16)
    np.save(out / "text_embeds.npy", text)
    (out / "labels.json").write_text(json.dumps({
        "hf_model": cfg.hf_model,
        "prompts": prompts,
        "emergency": [True] * len(cfg.emergency_prompts) + [False] * len(cfg.other_prompts),
        "logit_scale": logit_scale,
        "input_size": size,
        "mean": list(proc.image_mean),
        "std": list(proc.image_std),
    }, indent=2))
    print(f"Saved {out}/image_encoder.xml, text_embeds.npy {text.shape}, labels.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
