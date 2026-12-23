import csv
import math
from collections import Counter
from dataclasses import dataclass, field

from car_details import CarDetails


DEFAULT_GATE = (0.15, 0.65, 0.90, 0.65)  # Normalized endpoints across Cars.mp4
VEHICLES = {"bicycle", "car", "motorcycle", "bus", "truck"}
CAMERA_ID = "CAM_01"


@dataclass
class Track:
    last_seen: int = 0
    side: int = 0
    plates: Counter = field(default_factory=Counter)
    details: CarDetails = CarDetails()


class Gate:
    def __init__(self, width, height, endpoints=DEFAULT_GATE):
        x1, y1, x2, y2 = endpoints
        dx, dy = (x2 - x1) * width, (y2 - y1) * height
        self.length = math.hypot(dx, dy)
        if self.length < 1 or not all(0 <= v <= 1 for v in endpoints):
            raise ValueError("Gate endpoints must be distinct and within [0, 1]")
        self.x, self.y = x1 * width, y1 * height
        self.ux, self.uy = dx / self.length, dy / self.length
        self.margin = 0.02 * height
        points = ((self.x, self.y), (x2 * width, y2 * height))
        self.lines = [
            [(round(x - offset * self.uy), round(y + offset * self.ux)) for x, y in points]
            for offset in (-self.margin, self.margin)
        ]
        self.scale = max(0.45, height / 900)
        self.stroke = max(1, round(2 * self.scale))
        self.tracks = {}
        self.events = []
        self.counts = Counter()

    def get_track(self, track_id, frame):
        if track_id not in self.tracks or frame - self.tracks[track_id].last_seen > 30:
            self.tracks[track_id] = Track(last_seen=frame)
        return self.tracks[track_id]

    def update(self, frame, objects, plates):
        # Match ByteTrack's 30-frame lost-track buffer.
        self.tracks = {k: t for k, t in self.tracks.items() if frame - t.last_seen <= 30}
        vehicles = []
        for track_id, label, x1, y1, x2, y2 in objects:
            if label != "person" and label not in VEHICLES:
                continue
            track = self.get_track(track_id, frame)
            track.last_seen = frame
            if label in VEHICLES:
                vehicles.append((track, x1, y1, x2, y2))

            # Project the bottom centre along and perpendicular to the finite gate.
            x, y = (x1 + x2) / 2 - self.x, y2 - self.y
            if not 0 <= x * self.ux + y * self.uy <= self.length:
                track.side = 0  # Went around an endpoint.
                continue
            distance = y * self.ux - x * self.uy
            if abs(distance) <= self.margin:
                continue  # Keep the last confirmed side through the buffer.
            side = 1 if distance > 0 else -1
            if track.side and side != track.side:
                direction = "ENTRY" if side > 0 else "EXIT"
                self.counts[direction] += 1
                self.events.append((frame, track_id, label, direction, track))
            track.side = side

        # Only use a read if exactly one tracked vehicle contains the plate.
        for plate in plates:
            if plate.number:
                a, b, c, d = plate.box
                owners = [
                    t for t, left, top, right, bottom in vehicles
                    if left <= a and top <= b and c <= right and d <= bottom
                ]
                if len(owners) == 1:
                    owners[0].plates[plate.number] += 1

    def save(self, path, fps):
        # Later frames often give a clearer plate than the crossing frame.
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["frame_index", "time_s", "camera_id", "track_id", "class", "event",
                             "plate_number", *CarDetails._fields])
            for frame, track_id, label, direction, track in self.events:
                number = track.plates.most_common(1)[0][0] if label in VEHICLES and track.plates else ""
                car = track.details if label == "car" else CarDetails()
                writer.writerow([frame, f"{frame / fps:.6f}", CAMERA_ID, track_id, label, direction, number, *car])

    def draw_lines(self, image):
        import cv2

        for start, end in self.lines:
            cv2.line(image, start, end, (255, 195, 40), self.stroke, cv2.LINE_AA)
        for a, b in zip(*self.lines):
            cv2.line(image, a, b, (0, 220, 255), self.stroke, cv2.LINE_AA)

    def draw_counts(self, image):
        import cv2

        scale = self.scale

        def text(value, x, y, color):
            cv2.putText(image, value, (round(x * scale), round(y * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color, self.stroke, cv2.LINE_AA)

        cv2.rectangle(image, (0, 0), (round(422 * scale), round(90 * scale)), (30, 25, 20), -1)
        text(f"ENTRY  {self.counts['ENTRY']}", 16, 35, (130, 245, 100))
        text(f"EXIT  {self.counts['EXIT']}", 231, 35, (100, 105, 255))
        if self.events:
            _, track_id, label, direction, _ = self.events[-1]
            text(f"Last  {direction}  {label} #{track_id}", 16, 75, (245, 245, 245))
