import argparse
import hashlib
import math
import os
import ssl
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen


WEIGHTS = Path(__file__).resolve().with_name("license-plate-finetune-v1n.onnx")
WEIGHTS_URL = (
    "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/"
    "0f8dc030388b3660418ac7d8c37d3a40148064c1/license-plate-finetune-v1n.onnx"
)
WEIGHTS_SHA256 = "693133a1db97a3ba1e90068986f80afb72c3fcddb681e57181a89a9a3dc351d6"
OCR_MODEL = "cct-xs-v2-global-model"
DEFAULT_OCR_CONFIDENCE = 0.80
REGION_CONFIDENCE = 0.90


@dataclass
class PlateDetection:
    box: tuple[float, float, float, float]
    confidence: float
    class_name: str
    number: str = ""
    ocr_confidence: float | None = None
    region: str = ""
    region_confidence: float | None = None


def verify_weights(path: Path) -> None:
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        raise RuntimeError(f"Model checksum does not match: {path}")


def get_weights() -> Path:
    if WEIGHTS.is_file():
        verify_weights(WEIGHTS)
        return WEIGHTS

    print(f"Downloading {WEIGHTS.name} from Hugging Face…", flush=True)
    with TemporaryDirectory(prefix=".plate-model-", dir=WEIGHTS.parent) as temporary:
        downloaded = Path(temporary) / WEIGHTS.name
        with urlopen(WEIGHTS_URL, timeout=30) as response, downloaded.open("wb") as file:
            copyfileobj(response, file)
        verify_weights(downloaded)
        downloaded.replace(WEIGHTS)
    return WEIGHTS


class PlateDetector:
    def __init__(self, confidence: float, ocr_confidence: float) -> None:
        import certifi
        from fast_plate_ocr import LicensePlateRecognizer
        from ultralytics import YOLO

        # Both model downloads use urllib. Some macOS Python installs lack a CA bundle.
        if ssl.get_default_verify_paths().cafile is None:
            os.environ.setdefault("SSL_CERT_FILE", certifi.where())

        self.confidence = confidence
        self.ocr_confidence = ocr_confidence
        self.model = YOLO(get_weights(), task="detect")
        self.recognizer = LicensePlateRecognizer(OCR_MODEL, device="cpu")

    def predict(self, frame) -> list[PlateDetection]:
        import cv2

        result = self.model.predict(
            frame, conf=self.confidence, imgsz=640, device="cpu", verbose=False
        )[0]
        height, width = frame.shape[:2]
        detections = []
        cropped_detections = []
        crops = []

        for x1, y1, x2, y2, score, class_id in result.boxes.data.tolist():
            detection = PlateDetection((x1, y1, x2, y2), score, result.names[int(class_id)])
            detections.append(detection)

            left = max(0, math.floor(x1))
            top = max(0, math.floor(y1))
            right = min(width, math.ceil(x2))
            bottom = min(height, math.ceil(y2))
            if left < right and top < bottom:
                # The OCR model expects RGB crops from the original frame.
                crops.append(cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2RGB))
                cropped_detections.append(detection)

        if crops:
            predictions = self.recognizer.run(crops, return_confidence=True)
            for detection, prediction in zip(cropped_detections, predictions, strict=True):
                number = prediction.plate
                if not number.isalnum() or prediction.char_probs is None:
                    continue

                # Ignore trailing padding scores and let the least certain character set the score.
                detection.ocr_confidence = float(prediction.char_probs[: len(number)].min())
                if detection.ocr_confidence < self.ocr_confidence:
                    continue

                detection.number = number
                detection.region_confidence = prediction.region_prob
                if (
                    prediction.region not in (None, "Unknown")
                    and prediction.region_prob is not None
                    and prediction.region_prob >= REGION_CONFIDENCE
                ):
                    detection.region = prediction.region

        return detections


def detect_plates(
    video: Path, output: Path, confidence: float, *, ocr_confidence: float = DEFAULT_OCR_CONFIDENCE
) -> None:
    from detect_video import process_video

    process_video(
        video,
        output,
        confidence,
        plate_detector=PlateDetector(confidence, ocr_confidence),
        detect_objects=False,
        annotated_name=f"{video.stem}.mp4",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Find and read number plates in a recorded video.")
    parser.add_argument("video", type=Path, help="recorded video file")
    parser.add_argument("--output-dir", type=Path, help="new directory for the annotated video and CSV")
    parser.add_argument(
        "--confidence", type=float, default=0.25, help="minimum confidence (default: 0.25)"
    )
    add_ocr_confidence_argument(parser)
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video file does not exist: {args.video}")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if not 0 <= args.ocr_confidence <= 1:
        parser.error("--ocr-confidence must be between 0 and 1")

    output = args.output_dir or Path("runs") / f"{args.video.stem}-plates"
    if output.exists() or output.is_symlink():
        parser.error(f"Output path already exists: {output}. Choose a new --output-dir.")

    try:
        detect_plates(args.video, output, args.confidence, ocr_confidence=args.ocr_confidence)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


def add_ocr_confidence_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ocr-confidence",
        type=float,
        default=DEFAULT_OCR_CONFIDENCE,
        help=f"minimum confidence for each plate character (default: {DEFAULT_OCR_CONFIDENCE:.2f})",
    )


if __name__ == "__main__":
    main()
