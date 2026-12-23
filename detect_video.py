import argparse
import csv
import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from car_details import CarDetails, identify_car
from detect_plates import DEFAULT_OCR_CONFIDENCE, PlateDetector, add_ocr_confidence_argument
from entry_exit import DEFAULT_GATE, Gate


DETECTION_COLUMNS = ["frame_index", "time_s", "class", "confidence", "x1", "y1", "x2", "y2"]
PLATE_COLUMNS = ["plate_number", "ocr_confidence", "region", "region_confidence"]


def detect_video(
    source: Path,
    output: Path,
    confidence: float,
    *,
    plates: bool = True,
    ocr_confidence: float = DEFAULT_OCR_CONFIDENCE,
    gate=DEFAULT_GATE,
) -> None:
    plate_detector = PlateDetector(confidence, ocr_confidence) if plates else None
    process_video(source, output, confidence, plate_detector=plate_detector, gate=gate)


def process_video(
    source: Path,
    output: Path,
    confidence: float,
    *,
    plate_detector: PlateDetector | None,
    detect_objects: bool = True,
    annotated_name: str = "annotated.mp4",
    gate=DEFAULT_GATE,
) -> None:
    import cv2
    from ultralytics import YOLO
    from ultralytics.utils.plotting import Annotator, colors

    output.parent.mkdir(parents=True, exist_ok=True)
    csv_name = "detections.csv" if detect_objects else "plates.csv"
    track_columns = ["track_id", *CarDetails._fields] if detect_objects else []
    empty_track_fields = [""] * len(track_columns)
    plate_columns = PLATE_COLUMNS if plate_detector is not None else []
    empty_plate_fields = [""] * len(plate_columns)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary)
        with ExitStack() as resources:
            capture = cv2.VideoCapture(str(source))
            resources.callback(capture.release)
            if not capture.isOpened():
                raise RuntimeError(f"Could not open video: {source}")

            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise RuntimeError(f"Could not determine the frame rate: {source}")

            has_frame, frame = capture.read()
            if not has_frame:
                raise RuntimeError(f"Could not read the first frame: {source}")

            height, width = frame.shape[:2]
            crossings = Gate(width, height, gate) if detect_objects else None
            pad_bottom, pad_right = height % 2, width % 2
            annotated_path = staging / annotated_name
            writer = cv2.VideoWriter(
                str(annotated_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width + pad_right, height + pad_bottom),
            )
            resources.callback(writer.release)
            if not writer.isOpened():
                raise RuntimeError("Could not open the annotated MP4 for writing")

            csv_file = resources.enter_context(
                (staging / csv_name).open("w", encoding="utf-8", newline="")
            )
            detections = csv.writer(csv_file)
            detections.writerow([*DETECTION_COLUMNS, *track_columns, *plate_columns])

            object_model = YOLO("yolo11n.pt") if detect_objects else None
            frame_index = 0
            detection_count = 0
            plate_count = 0
            read_count = 0
            started_at = perf_counter()
            while has_frame:
                time_s = f"{frame_index / fps:.6f}"
                annotated = frame
                objects = []
                plates = plate_detector.predict(frame) if plate_detector is not None else []
                if object_model is not None:
                    results = object_model.track(
                        frame, persist=True, tracker="bytetrack.yaml",
                        conf=confidence, imgsz=640, device="cpu", verbose=False,
                    )
                    # Keep car crops free of gate lines and labels.
                    annotated = frame.copy()
                    crossings.draw_lines(annotated)
                    annotator = Annotator(annotated)
                    for result in results:
                        # YOLO omits the ID column when no tracks are confirmed.
                        for x1, y1, x2, y2, *track_id, score, class_id in result.boxes.data.tolist():
                            label = result.names[int(class_id)]
                            object_id = int(track_id[0]) if track_id else None
                            car = CarDetails()
                            caption = label
                            if object_id is not None:
                                objects.append((object_id, label, x1, y1, x2, y2))
                                caption = f"id:{object_id} {label}"
                                if label == "car":
                                    track = crossings.get_track(object_id, frame_index)
                                    if not track.details.car_color:
                                        track.details = identify_car(frame[int(y1):int(y2), int(x1):int(x2)])
                                    car = track.details
                                    if car.car_color:
                                        caption = (f"#{object_id} {car.car_color} {car.car_model} "
                                                   f"{car.model_confidence:.0%}")
                            annotator.box_label((x1, y1, x2, y2), caption,
                                                color=colors(object_id or int(class_id), True))
                            detections.writerow(
                                [
                                    frame_index,
                                    time_s,
                                    label,
                                    f"{score:.6f}",
                                    round(x1, 2),
                                    round(y1, 2),
                                    round(x2, 2),
                                    round(y2, 2),
                                    object_id,
                                    *car,
                                    *empty_plate_fields,
                                ]
                            )
                            detection_count += 1
                    annotated = annotator.result()

                if plates:
                    annotator = Annotator(annotated)
                    for plate in plates:
                        detections.writerow(
                            [
                                frame_index,
                                time_s,
                                plate.class_name,
                                f"{plate.confidence:.6f}",
                                *(round(coordinate, 2) for coordinate in plate.box),
                                *empty_track_fields,
                                plate.number,
                                plate.ocr_confidence,
                                plate.region,
                                plate.region_confidence,
                            ]
                        )
                        label = f"{plate.class_name} {plate.confidence:.2f}"
                        if plate.number:
                            label = f"{plate.number} OCR {plate.ocr_confidence:.2f}"
                            read_count += 1
                        annotator.box_label(plate.box, label, color=colors(0, True))
                    annotated = annotator.result()
                    plate_count += len(plates)
                    detection_count += len(plates)

                if crossings is not None:
                    crossings.update(frame_index, objects, plates)
                    crossings.draw_counts(annotated)

                # Pad odd dimensions so MP4 encoding keeps the full image.
                if pad_bottom or pad_right:
                    annotated = cv2.copyMakeBorder(
                        annotated, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT
                    )
                writer.write(annotated)
                frame_index += 1
                has_frame, frame = capture.read()

        if crossings is not None:
            crossings.save(staging / "events.csv", fps)
        if not annotated_path.is_file() or annotated_path.stat().st_size == 0:
            raise RuntimeError(f"Could not write an annotated video for {source}")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output path already exists: {output}")
        staging.rename(output)
    elapsed = perf_counter() - started_at
    print(
        f"Processed {frame_index} frames with {detection_count} detections "
        f"({frame_index / elapsed:.1f} frames/s)."
    )
    if plate_detector is not None:
        print(f"Read plate numbers for {read_count} of {plate_count} plate detections.")
    if crossings is not None:
        print(f"Saved {crossings.counts['ENTRY']} entries and {crossings.counts['EXIT']} exits to events.csv.")
    print(f"Saved {annotated_name} and {csv_name} in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track COCO objects, count gate crossings and read plates in a recorded video."
    )
    parser.add_argument("video", type=Path, help="recorded video file")
    parser.add_argument("--output-dir", type=Path, help="new directory for the results")
    parser.add_argument(
        "--gate", type=float, nargs=4, default=DEFAULT_GATE, metavar=("X1", "Y1", "X2", "Y2"),
        help="normalized gate endpoints (0 to 1). Swap endpoints to reverse entry and exit",
    )
    parser.add_argument(
        "--plates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="detect and read number plates (enabled by default)",
    )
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

    run_name = f"{args.video.stem}-combined" if args.plates else args.video.stem
    output = args.output_dir or Path("runs") / run_name
    if output.exists() or output.is_symlink():
        parser.error(f"Output path already exists: {output}. Choose a new --output-dir.")

    try:
        detect_video(
            args.video, output, args.confidence, plates=args.plates,
            ocr_confidence=args.ocr_confidence, gate=args.gate,
        )
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
