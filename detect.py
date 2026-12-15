from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
from PIL import Image

from emotion_net import EMOTION_CLASSES
from emotion_net.dataset import get_eval_transforms
from emotion_net.model import create_emotion_model


def load_model(weights_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    model = create_emotion_model(num_classes=len(EMOTION_CLASSES), pretrained=False).to(device)
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict_crop(
    model: torch.nn.Module,
    bgr_crop,
    transform,
    device: torch.device,
) -> tuple[str, float]:
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    tensor = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
    probs = torch.softmax(model(tensor), dim=1)[0]
    idx = int(probs.argmax().item())
    return EMOTION_CLASSES[idx], float(probs[idx].item())


def annotate_frame(
    frame,
    model: torch.nn.Module,
    cascade: cv2.CascadeClassifier | None,
    transform,
    device: torch.device,
    no_face_detect: bool = False,
):
    out = frame.copy()
    h, w = out.shape[:2]

    if no_face_detect or cascade is None:
        boxes = [(0, 0, w, h)]
    else:
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        detected = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        boxes = list(detected) if len(detected) > 0 else [(0, 0, w, h)]

    results = []
    for (x, y, bw, bh) in boxes:
        crop = out[y : y + bh, x : x + bw]
        label, conf = predict_crop(model, crop, transform, device)
        results.append((label, conf, (int(x), int(y), int(bw), int(bh))))

        cv2.rectangle(out, (x, y), (x + bw, y + bh), (0, 200, 70), 2)
        text = f"{label}: {conf * 100:.1f}%"
        ty = y - 8 if y > 24 else y + 20
        cv2.putText(
            out,
            text,
            (x + 2, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 70),
            2,
            cv2.LINE_AA,
        )
    return out, results


def main() -> None:
    parser = argparse.ArgumentParser(description="Facial emotion detector (ResNet18 + OpenCV)")
    parser.add_argument("--image", type=str, help="Path to input image")
    parser.add_argument("--output", type=str, help="Path to save annotated image")
    parser.add_argument("--no-face-detect", action="store_true", help="Classify full image without Haar face crop")
    parser.add_argument("--webcam", action="store_true", help="Run live webcam detection (press q to quit)")
    parser.add_argument("--weights", type=str, default="weights/emotion_resnet18.pt", help="Model checkpoint path")
    args = parser.parse_args()

    if not args.image and not args.webcam:
        parser.error("Specify --image <path> or --webcam")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(Path(args.weights), device)
    transform = get_eval_transforms(112)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        annotated, results = annotate_frame(
            frame, model, cascade, transform, device, no_face_detect=args.no_face_detect
        )
        for label, conf, box in results:
            print(f"emotion={label} confidence={conf:.4f} box={box}")
        out_path = Path(args.output) if args.output else Path(args.image).with_stem(Path(args.image).stem + "_pred")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), annotated)
        print(f"Saved: {out_path}")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, _ = annotate_frame(
                frame, model, cascade, transform, device, no_face_detect=args.no_face_detect
            )
            cv2.imshow("Emotion Detection (q to quit)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
