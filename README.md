# Human action recognition: CLIP vs fine-tuned ViT, served with FastAPI

Classifies what a person in an image is doing, across 15 actions (calling, clapping, cycling, dancing, drinking, eating, fighting, hugging, laughing, listening to music, running, sitting, sleeping, texting, using a laptop). The project compares three approaches **on the same held-out test split** and deploys the fine-tuned model behind a FastAPI service with a Dockerfile.

Dataset: [`Bingsu/Human_Action_Recognition`](https://huggingface.co/datasets/Bingsu/Human_Action_Recognition) on Hugging Face (ODbL licence), 12,600 labelled images with 840 per class.

## Results (test split, 1,260 images, 84 per class)

| Method | Trainable params | Training time (Apple M-series) | Accuracy | Macro-F1 | Top-3 |
|---|---|---|---|---|---|
| CLIP ViT-B/32, zero-shot | 0 | none | 83.7% | 0.834 | 95.7% |
| **CLIP ViT-B/32 + linear probe** | 7.7K | feature extraction once, then seconds | **89.6%** | **0.895** | **98.1%** |
| ViT-B/16 (ImageNet-21k) fully fine-tuned | 86M | 19 min, 4 epochs | 86.6% | 0.865 | 96.4% |

![CLIP linear probe confusion matrix](reports/confusion_clip_probe.png)

**Takeaways**

- **The cheapest model wins.** A logistic regression on frozen CLIP features beats fully fine-tuning an 86M-parameter ViT by 3 points, while training about 10,000× fewer parameters. CLIP was pretrained on image–caption pairs, which already describe actions ("a man riding a bike"). The ViT backbone was pretrained on object labels only. Picking the backbone well mattered more than fine-tuning harder.
- **Zero-shot is a strong baseline.** With no labelled data at all, CLIP reaches 83.7%. That's useful for cold-starting a new action class before any data is collected.
- **The errors make sense.** The weakest classes are *sitting* (F1 0.77), *listening to music* and *texting*. Their confusions (*listening to music* → *texting*, *laughing* → *hugging*) come from shared posture and props, such as a person holding a phone either way. A model looking at a single frame can't separate them reliably, which points to video or pose keypoints as the next step.
- The fine-tuned ViT does win on some classes: *texting* (0.83 vs 0.80), *listening to music* and *cycling*. An ensemble of the two would likely help.

Per-class F1 for every method is in [reports/metrics_clip.json](reports/metrics_clip.json) and [reports/metrics_vit.json](reports/metrics_vit.json).

### Evaluation protocol

The dataset's own "test" split has **no labels** (every label is 0), so a model that predicted only *calling* would score 100% on it. All results here come from a **stratified 80/10/10 train/validation/test split of the labelled data, with a fixed seed** ([har/data.py](har/data.py)). The ViT checkpoint was chosen on validation accuracy and evaluated on the test set once.

## Quick start

```bash
pip install -r requirements.txt

python -m har.probe       # CLIP zero-shot + linear probe   -> reports/metrics_clip.json
python -m har.finetune    # ViT fine-tuning                 -> artifacts/vit-har, reports/metrics_vit.json
pytest -q                 # 5 tests, offline (the API is tested against a tiny random ViT)
```

## Serving

```bash
MODEL_DIR=artifacts/vit-har uvicorn serve.app:app --port 8000

curl -F "file=@person.jpg" "localhost:8000/predict?top_k=3"
```

```json
{"predictions":[{"label":"cycling","probability":0.7946},
                {"label":"running","probability":0.0198},
                {"label":"using_laptop","probability":0.0168}],
 "latency_ms":36.1}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check, plus which model and device are loaded |
| `GET /labels` | Class names |
| `POST /predict?top_k=k` | Image upload; returns the top-k actions with probabilities. Rejects non-images (415) and files over 10 MB (413). |

The model loads once, at startup. CPU inference takes about 36 ms per image.

The scores look low, around 0.77 for a correct top prediction, because training used label smoothing (0.1), which keeps the model from being overconfident. The ranking is what matters.

### Docker

```bash
python -m har.finetune                   # produces artifacts/vit-har
docker build -t action-recognition .
docker run -p 8000:8000 action-recognition
```

The image uses CPU-only PyTorch (about 1 GB smaller than the CUDA build), runs as a non-root user and includes a health check. The service was tested locally with uvicorn; the Docker build has not been run in this environment. The model weights (327 MB) are not in git, so recreate them with `python -m har.finetune`.

## Project layout

```
har/data.py       dataset loading + stratified split
har/probe.py      CLIP zero-shot (prompt ensemble) and linear probe
har/finetune.py   ViT fine-tuning: AdamW, warm-up + cosine, label smoothing, augmentation, best-on-val checkpoint
har/metrics.py    accuracy, macro-F1, top-k, per-class F1, confusion matrix
serve/app.py      FastAPI service
Dockerfile        CPU inference image
```

## Next steps

- Serve the CLIP-probe model, since it's more accurate and much smaller
- Ensemble CLIP and ViT predictions
- Add pose keypoints (e.g. from a pose estimator) as features, to separate sitting from texting from listening to music
- Batch inference and ONNX export for lower latency
