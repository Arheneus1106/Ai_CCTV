# AI-Based Object Recognition in CCTV Video and Event Generation with Apache Kafka

This master’s thesis explores how a single CCTV camera at a construction-site gate can detect people and vehicles and report when they enter or leave the site. The goal is to turn a gate crossing into a structured event that another application can consume. For example, a car entering the site should produce one entry event, even if it appears in dozens of consecutive video frames.

## How it works

1. **Capture video.** OpenCV reads frames from a recorded video during development and from a live CCTV stream during deployment.
2. **Detect people and vehicles.** A lightweight YOLO model identifies objects in each frame and returns their locations and confidence scores.
3. **Track gate crossings.** ByteTrack links detections across frames and assigns each tracked object a temporary ID. The direction in which a track crosses a virtual line at the gate determines whether it is an entry or an exit.
4. **Publish events.** When a crossing is confirmed, a Python producer sends an event to Apache Kafka with the timestamp, camera ID, object class, track ID and crossing direction.

## Scope and evaluation

The first phase focuses on detecting people and vehicles in recorded footage. Later phases add live video, tracking and Kafka integration. A Raspberry Pi 5 is the target device for running the detection and tracking pipeline at the gate.

The evaluation compares detections and crossing events against manually labelled footage. It measures detection precision and recall, missed or duplicate crossing events, processing speed, memory usage and the delay between a gate crossing and the arrival of its Kafka event.

## Phase 1 — Recorded video detection

The recorded-video pipeline runs two YOLO11n models on each frame. One detects people, bicycles, cars, motorcycles, buses and trucks. The other locates number plates, and FastPlateOCR reads the registration from the original frame. Inference runs locally on the CPU. [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/) · [Plate detector model card](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) · [FastPlateOCR documentation](https://ankandrew.github.io/fast-plate-ocr/latest/reference/inference/inference_class/)

Start with a short constant-frame-rate recording, such as a 15–30 second clip with both people and vehicles in view.

From the project directory, use Python 3.12 to set up the environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Save a recording as `videos/Gate.mp4` or pass its existing path.

```sh
python detect_video.py videos/Gate.mp4
```

On the first run, missing YOLO weights are downloaded into the project directory and OCR weights into the FastPlateOCR cache. This command saves two files in `runs/Gate-combined/`.

- `annotated.mp4` shows both models' boxes and any recognized registration numbers on the same frames.
- `detections.csv` has one row per detection from either model, with the zero-based frame index, estimated video time, class, detection confidence and bounding box in source pixels. Plate rows also include the registration number, OCR confidence, and estimated region with its confidence when available. The plate fields are blank on other rows. Video time is in seconds from the start of the recording, calculated from the nominal frame rate.

`--confidence` applies to both YOLO models. `--ocr-confidence` sets the minimum score for each registration character and defaults to `0.80`. Plate detections below the OCR threshold have a blank registration. For accepted registrations, the CSV includes an estimated region if the model identifies one with a score of at least `0.90`.

For the first thesis check, watch the annotated clip and manually label people and vehicles in a few frames. Compare those labels against the matching CSV rows and record missed objects and false detections. Use a new output directory to compare a different confidence threshold on the same clip.

```sh
python detect_video.py videos/Gate.mp4 --confidence 0.40 --output-dir runs/Gate-conf-040
```

For standalone evaluation, `python detect_video.py videos/Gate.mp4 --no-plates` runs the people and vehicle detector and writes to `runs/Gate/`. `python detect_plates.py videos/Gate.mp4` runs plate detection and OCR and writes to `runs/Gate-plates/`.
