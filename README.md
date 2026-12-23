# AI-Based Object Recognition in CCTV Video and Event Generation with Apache Kafka

This master’s thesis explores how a single CCTV camera at a construction-site gate can detect people and vehicles and report when they enter or leave the site. The goal is to turn a gate crossing into a structured event that another application can consume. For example, a car entering the site should produce one entry event, even if it appears in dozens of consecutive video frames.

## How it works

1. **Capture video.** OpenCV reads frames from a recorded video during development and from a live CCTV stream during deployment.
2. **Detect people and vehicles.** A lightweight YOLO model identifies objects in each frame and returns their locations and confidence scores.
3. **Track gate crossings.** ByteTrack links detections across frames and assigns each tracked object a temporary ID. Two parallel lines mark the virtual gate.
4. **Record events.** Each completed crossing produces a row in `events.csv`. Kafka publishing is planned for a later phase.

## Scope and evaluation

The first phase tracks objects and counts crossings in recorded footage. Later phases add live video and Kafka integration. A Raspberry Pi 5 is the target device for running the detection and tracking pipeline at the gate.

The evaluation compares detections and crossing events against manually labelled footage. It measures detection precision and recall, missed or duplicate crossing events, processing speed, memory usage and the delay between a gate crossing and the arrival of its Kafka event.

## Phase 1 — Recorded video tracking

The recorded-video pipeline runs two YOLO11n models on each frame. One detects all 80 COCO classes, and ByteTrack links objects across frames. The other locates number plates, and FastPlateOCR reads the registration from the original frame. Inference runs locally on the CPU. [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/) · [Plate detector model card](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) · [FastPlateOCR documentation](https://ankandrew.github.io/fast-plate-ocr/latest/reference/inference/inference_class/)

Start with a short constant-frame-rate recording, such as a 15–30 second clip with both people and vehicles in view.

From the project directory, use Python 3.12 to set up the environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the combined pipeline on the highway clip or pass another recording's path.

```sh
python detect_video.py videos/Cars.mp4
```

On the first run, missing YOLO weights are downloaded into the project directory and OCR weights into the FastPlateOCR cache. This command saves three files in `runs/Cars-combined/`. For a repeat run, choose a new directory with `--output-dir`.

- `annotated.mp4` shows tracked objects, plates, gate boundaries, running counts and the latest crossing.
- `events.csv` records the frame, video time, camera ID (`CAM_01`), track ID, class, direction and optional plate number. The most frequent accepted reading for that track wins, including readings after the crossing. A plate must fit inside exactly one tracked vehicle box to be matched.
- `detections.csv` has one row per detection from either model, with the zero-based frame index, estimated video time, class, detection confidence and bounding box in source pixels. Plate rows also include the registration number, OCR confidence, and estimated region with its confidence when available. The plate fields are blank on other rows. Video time is in seconds from the start of the recording, calculated from the nominal frame rate.

The CSV’s `track_id` matches the ID shown in the video. It is blank for plate rows and any detections awaiting confirmation. IDs are local to one video run. An object can get a new ID after leaving the frame or being hidden for too long.

For tracked cars, the video and both CSVs show estimated paint color, make and model, and a model score (`car_color`, `car_model`, `model_confidence`). The first usable view is reused for that track. Small cars may have blank fields. Shadows and reflections can affect color. The [European dashcam classifier by rdo1](https://huggingface.co/rdo1/euro-dashcam-vehicle-classifier-117) covers 117 models and downloads once into `.vehicle-models/` (107 MiB, CC BY-NC 4.0, noncommercial use). Treat low scores as uncertain.

`--confidence` applies to both YOLO models. `--ocr-confidence` sets the minimum score for each registration character and defaults to `0.80`. Plate detections below the OCR threshold have a blank registration. For accepted registrations, the CSV includes an estimated region if the model identifies one with a score of at least `0.90`.

## Gate placement

The default `--gate 0.15 0.65 0.90 0.65` spans both carriageways in `Cars.mp4`. Coordinates are the two endpoints of the centre line as fractions of frame width and height, measured from the top left. The two boundaries sit 2% of frame height on either side. Moving toward the camera (downward) counts as `ENTRY` and moving away counts as `EXIT`. Swap the endpoints to reverse the directions.

```sh
python detect_video.py videos/Cars.mp4 --gate 0.90 0.65 0.15 0.65 --output-dir runs/Cars-reversed
```

Only people, bicycles, motorcycles, cars, buses and trucks generate events. The bottom centre of the tracked box must move from one side of the buffer to the other within the gate span. Starting in the buffer, stopping there or turning back produces no event. A complete return crossing counts again. Losing the track ID during a crossing can cause a missed event.

Use `--no-plates` for tracking and counting without OCR. `python detect_plates.py videos/Cars.mp4` runs plate detection and OCR alone.
