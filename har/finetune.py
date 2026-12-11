"""Full fine-tuning of a Vision Transformer.

    python -m har.finetune [--model google/vit-base-patch16-224-in21k] [--epochs 4]

Plain PyTorch loop (no Trainer) so every training choice is visible: AdamW,
linear warm-up + cosine decay, label smoothing, augmentation, best-on-validation
checkpointing, then a single evaluation on the untouched test split.
The best model is saved in Hugging Face format, which the FastAPI service loads.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .data import splits
from .metrics import plot_confusion, summarise, top_k_accuracy
from .probe import device


class ImageDataset(Dataset):
    def __init__(self, hf_split, transform):
        self.ds, self.transform = hf_split, transform

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        row = self.ds[i]
        return self.transform(row["image"].convert("RGB")), row["labels"]


def build_transforms(size: int, mean, std):
    train = T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.2),
        T.ToTensor(), T.Normalize(mean, std),
    ])
    evaluation = T.Compose([T.Resize(int(size * 1.14)), T.CenterCrop(size), T.ToTensor(), T.Normalize(mean, std)])
    return train, evaluation


@torch.no_grad()
def predict(model, loader, dev) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(model(pixel_values=x.to(dev)).logits.softmax(-1).float().cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def main() -> None:
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/vit-base-patch16-224-in21k")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--save", default="artifacts/vit-har")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = device()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    data, names = splits()
    processor = AutoImageProcessor.from_pretrained(args.model)
    size = processor.size.get("height", 224)
    train_tf, eval_tf = build_transforms(size, processor.image_mean, processor.image_std)
    loaders = {
        "train": DataLoader(ImageDataset(data["train"], train_tf), args.batch, shuffle=True),
        "val": DataLoader(ImageDataset(data["val"], eval_tf), 64),
        "test": DataLoader(ImageDataset(data["test"], eval_tf), 64),
    }
    model = AutoModelForImageClassification.from_pretrained(
        args.model, num_labels=len(names),
        id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)},
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    total = args.epochs * len(loaders["train"])
    warmup = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warmup) if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / (total - warmup))))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    print(f"device={dev}  train={len(data['train'])}  val={len(data['val'])}  test={len(data['test'])}  steps={total}")

    best, history, t0 = -1.0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, (x, y) in enumerate(loaders["train"], 1):
            loss = loss_fn(model(pixel_values=x.to(dev)).logits, y.to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(loaders['train'])} loss {running / step:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        p_val, y_val = predict(model, loaders["val"], dev)
        val_acc = float((p_val.argmax(1) == y_val).mean())
        history.append({"epoch": epoch, "train_loss": round(running / len(loaders["train"]), 4), "val_accuracy": round(val_acc, 4)})
        print(f"epoch {epoch}: train loss {running / len(loaders['train']):.4f}  val acc {val_acc:.4f}", flush=True)
        if val_acc > best:
            best = val_acc
            model.save_pretrained(args.save)
            processor.save_pretrained(args.save)

    # Evaluate the best-on-validation checkpoint once on the untouched test split.
    model = AutoModelForImageClassification.from_pretrained(args.save).to(dev)
    p_test, y_test = predict(model, loaders["test"], dev)
    result = {**summarise(y_test, p_test.argmax(1), names), "top3_accuracy": top_k_accuracy(y_test, p_test)}
    print(f"test: acc={result['accuracy']:.4f}  macro-F1={result['macro_f1']:.4f}  top-3={result['top3_accuracy']:.4f}")
    plot_confusion(y_test, p_test.argmax(1), names, "Fine-tuned ViT-B/16, test split", out / "confusion_vit.png")
    (out / "metrics_vit.json").write_text(json.dumps({
        "model": args.model, "epochs": args.epochs, "lr": args.lr, "batch": args.batch,
        "train_minutes": round((time.time() - t0) / 60, 1), "history": history, "test": result}, indent=2))


if __name__ == "__main__":
    main()
