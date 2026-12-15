import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detect import annotate_frame, load_model
from emotion_net import EMOTION_CLASSES
from emotion_net.dataset import compute_class_weights, get_eval_transforms, get_train_transforms
from emotion_net.model import create_emotion_model


def test_classes_count():
    assert len(EMOTION_CLASSES) == 7
    assert "happy" in EMOTION_CLASSES
    assert "neutral" in EMOTION_CLASSES


def test_model_forward_shape():
    model = create_emotion_model(num_classes=7, pretrained=False)
    model.eval()
    x = torch.randn(2, 3, 112, 112)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 7)


def test_transforms_output_shape():
    img = Image.fromarray(np.zeros((48, 48, 3), dtype=np.uint8), mode="RGB")
    train_t = get_train_transforms(112)(img)
    eval_t = get_eval_transforms(112)(img)
    assert train_t.shape == (3, 112, 112)
    assert eval_t.shape == (3, 112, 112)


def test_compute_class_weights():
    labels = [0, 0, 0, 1, 2, 3, 4, 5, 6]
    weights = compute_class_weights(labels, num_classes=7)
    assert weights.shape == (7,)
    assert weights[1] > weights[0]


def test_annotate_frame_no_face_detect():
    model = create_emotion_model(num_classes=7, pretrained=False)
    model.eval()
    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    out, results = annotate_frame(
        frame,
        model=model,
        cascade=None,
        transform=get_eval_transforms(112),
        device=torch.device("cpu"),
        no_face_detect=True,
    )
    assert out.shape == frame.shape
    assert len(results) == 1
    label, conf, _ = results[0]
    assert label in EMOTION_CLASSES
    assert 0.0 <= conf <= 1.0


def test_trained_weights_inference_if_present():
    from pathlib import Path

    weights_path = Path("weights/emotion_resnet18.pt")
    if not weights_path.exists():
        return
    model = load_model(weights_path, torch.device("cpu"))
    x = torch.randn(1, 3, 112, 112)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 7)
