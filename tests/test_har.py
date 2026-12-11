import io

import numpy as np
import pytest
from PIL import Image

from har.data import stratified_split
from har.metrics import summarise, top_k_accuracy

NAMES = ["calling", "clapping", "running"]


def test_split_is_disjoint_stratified_and_reproducible():
    labels = np.repeat(np.arange(15), 840)
    tr, va, te = stratified_split(labels)
    assert len(set(tr) & set(va)) == len(set(tr) & set(te)) == len(set(va) & set(te)) == 0
    assert len(tr) + len(va) + len(te) == len(labels)
    assert (np.bincount(labels[te]) == 84).all() and (np.bincount(labels[va]) == 84).all()
    np.testing.assert_array_equal(te, stratified_split(labels)[2])


def test_metrics():
    y = np.array([0, 1, 2, 2])
    probs = np.array([[.8, .1, .1], [.2, .5, .3], [.1, .2, .7], [.6, .3, .1]])
    s = summarise(y, probs.argmax(1), NAMES)
    assert s["accuracy"] == 0.75 and s["per_class_f1"]["clapping"] == 1.0
    assert top_k_accuracy(y, probs, k=2) == 0.75
    assert top_k_accuracy(y, probs, k=3) == 1.0


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Serve a tiny randomly initialised ViT so the API is tested offline."""
    from fastapi.testclient import TestClient
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

    d = tmp_path_factory.mktemp("model")
    cfg = ViTConfig(image_size=32, patch_size=8, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                    intermediate_size=64, num_labels=3, id2label=dict(enumerate(NAMES)),
                    label2id={n: i for i, n in enumerate(NAMES)})
    ViTForImageClassification(cfg).save_pretrained(d)
    ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(d)

    from serve import app as service
    service.load_model(str(d))
    with TestClient(service.app) as c:
        yield c


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "orange").save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_labels(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/labels").json() == NAMES


def test_predict_returns_sorted_top_k(client):
    r = client.post("/predict?top_k=2", files={"file": ("x.png", _png(), "image/png")})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2 and {p["label"] for p in preds} <= set(NAMES)
    assert preds[0]["probability"] >= preds[1]["probability"]


def test_predict_rejects_non_images(client):
    r = client.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 415
