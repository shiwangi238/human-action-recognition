"""Baselines on frozen CLIP features: zero-shot and a linear probe.

    python -m har.probe [--model openai/clip-vit-base-patch32]

Cheap to run (feature extraction once, then seconds of training), so it sets the
bar that full fine-tuning has to beat to justify its cost.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from .data import splits
from .metrics import plot_confusion, summarise, top_k_accuracy

TEMPLATES = ["a photo of a person {}.", "a photo of someone {}.", "an image of people {}."]


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def _feat(out) -> torch.Tensor:
    return out if isinstance(out, torch.Tensor) else out.pooler_output


@torch.no_grad()
def embed(model, processor, images, dev: str, batch: int = 64) -> np.ndarray:
    feats = []
    for i in range(0, len(images), batch):
        px = processor(images=[im.convert("RGB") for im in images[i:i + batch]], return_tensors="pt")["pixel_values"]
        feats.append(torch.nn.functional.normalize(_feat(model.get_image_features(pixel_values=px.to(dev))), dim=-1).cpu())
    return torch.cat(feats).numpy()


@torch.no_grad()
def class_text_embeddings(model, processor, names: list[str], dev: str) -> torch.Tensor:
    rows = []
    for n in names:
        prompts = [t.format(n.replace("_", " ")) for t in TEMPLATES]
        inp = processor(text=prompts, return_tensors="pt", padding=True)
        e = torch.nn.functional.normalize(_feat(model.get_text_features(**{k: v.to(dev) for k, v in inp.items()})), dim=-1)
        rows.append(torch.nn.functional.normalize(e.mean(0), dim=0))
    return torch.stack(rows).cpu()


def main() -> None:
    from transformers import CLIPModel, CLIPProcessor

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--cache", default=".cache")
    args = ap.parse_args()
    out, cache = Path(args.out), Path(args.cache)
    out.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    dev = device()

    data, names = splits()
    model = CLIPModel.from_pretrained(args.model).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(args.model)
    tag = args.model.split("/")[-1]

    emb, y = {}, {}
    for split in ("train", "test"):
        f = cache / f"{split}_{tag}.npz"
        if f.exists():
            d = np.load(f)
            emb[split], y[split] = d["x"], d["y"]
        else:
            emb[split] = embed(model, proc, data[split]["image"], dev)
            y[split] = np.array(data[split]["labels"])
            np.savez_compressed(f, x=emb[split], y=y[split])

    text = class_text_embeddings(model, proc, names, dev)
    zs = (torch.from_numpy(emb["test"]) @ text.T).softmax(-1).numpy()
    probe = LogisticRegression(max_iter=3000).fit(emb["train"], y["train"])
    lp = probe.predict_proba(emb["test"])

    results = {}
    for name, p in {"clip_zero_shot": zs, "clip_linear_probe": lp}.items():
        results[name] = {**summarise(y["test"], p.argmax(1), names), "top3_accuracy": top_k_accuracy(y["test"], p)}
        print(f"{name:20s} acc={results[name]['accuracy']:.3f}  macro-F1={results[name]['macro_f1']:.3f}  "
              f"top-3={results[name]['top3_accuracy']:.3f}")
    plot_confusion(y["test"], lp.argmax(1), names, f"CLIP linear probe ({tag}), test split", out / "confusion_clip_probe.png")
    (out / "metrics_clip.json").write_text(json.dumps({"model": args.model, **results}, indent=2))


if __name__ == "__main__":
    main()
