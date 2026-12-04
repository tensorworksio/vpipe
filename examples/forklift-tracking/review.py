#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow"]
# ///
"""Makes a video to check the ids that vpipe-track --calibration gives: the cameras
in a column, each box in the color of its id, and the scene's map beside them, with
each id's trail.

    ./track.sh ... | review.py review.mp4 data/calibration.json data/map.png \\
        --camera Camera_0002=data/Camera_0002.mp4 ...

It passes the lines of vpipe-sink on, and draws the video at the end of its input,
from the video files (vpipe-sink's lines hold no pixels), at the original speed.
The cameras are drawn in the order of --camera, top to bottom: each one's arena is
named after it (/Camera_0002), as vpipe-track --calibration wants. The map is the
scene's map.png, placed with the calibration's scaleFactor and
translationToGlobalCoordinates: the floor outside the --floor areas, where no
camera detects objects, is darker. At the end, it prints on stderr, for each id, the
cameras that saw it and when.
"""

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from typing import IO, Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

PALETTE = [
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
]
GRAY = (150, 150, 150)
TRAIL_S = 5.0
UNSEEN_S = 30.0  # vpipe-track's --blind-age
TILE_W, TILE_H = 640, 360


class Colors:
    def __init__(self) -> None:
        self.of: dict[str, tuple[int, int, int]] = {}

    def __call__(self, name: str | None) -> tuple[int, int, int]:
        if name is None:
            return GRAY
        if name not in self.of:
            self.of[name] = PALETTE[len(self.of) % len(PALETTE)]
        return self.of[name]


def decoder(video: str, fps: float) -> IO[bytes]:
    """The frames of a video, at fps, as raw RGB tiles of TILE_W x TILE_H."""
    process = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", video, "-vf"]
        + [f"fps={fps},scale={TILE_W}:{TILE_H}", "-f", "rawvideo"]
        + ["-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    assert process.stdout is not None
    return process.stdout


class FloorMap:
    """The scene's map.png, cropped to an area in meters and scaled to a height."""

    def __init__(
        self,
        image: Image.Image,
        sensor: dict[str, Any],
        area: tuple[float, float, float, float],
        height: int,
        floors: list[tuple[float, ...]],
    ) -> None:
        self.k = float(sensor["scaleFactor"])
        t = sensor["translationToGlobalCoordinates"]
        self.tx, self.ty = float(t["x"]), float(t["y"])
        self.map_h = image.height
        x1, y1, x2, y2 = area
        left, top = self._pixel(x1, y2)
        right, bottom = self._pixel(x2, y1)
        left, top = max(0.0, left), max(0.0, top)
        right, bottom = min(float(image.width), right), min(float(image.height), bottom)
        self.left, self.top = left, top
        self.zoom = height / (bottom - top)
        width = int((right - left) * self.zoom) // 2 * 2  # H.264 wants even sizes
        crop = image.convert("RGB").crop((left, top, right, bottom))
        crop = crop.resize((width, height))
        if floors:
            # Darker where no camera detects objects
            pixels = np.array(crop)
            lit = np.zeros(pixels.shape[:2], bool)
            for fx1, fy1, fx2, fy2 in floors:
                a, b = self.on_map(fx1, fy2), self.on_map(fx2, fy1)
                lit[
                    max(0, int(a[1])) : max(0, int(b[1])),
                    max(0, int(a[0])) : max(0, int(b[0])),
                ] = True
            pixels[~lit] //= 2
            crop = Image.fromarray(pixels)
        self.image = crop

    def _pixel(self, x: float, y: float) -> tuple[float, float]:
        """World meters to the pixels of the whole map.png (its y axis down)."""
        return (x + self.tx) * self.k, self.map_h - (y + self.ty) * self.k

    def on_map(self, x: float, y: float) -> tuple[float, float]:
        """World meters to the pixels of the cropped, scaled map."""
        px, py = self._pixel(x, y)
        return (px - self.left) * self.zoom, (py - self.top) * self.zoom


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", help="the video to write, e.g. review.mp4")
    parser.add_argument("calibration", help="the scene's calibration.json")
    parser.add_argument("map", help="the scene's map.png")
    parser.add_argument(
        "--camera",
        action="append",
        required=True,
        metavar="ID=VIDEO",
        help="a camera's id, the name of its arena, and its video file (repeat, top "
        "to bottom)",
    )
    parser.add_argument(
        "--floor",
        action="append",
        default=[],
        metavar="X1,Y1,X2,Y2",
        help="an area where the cameras detect objects, as given to vpipe-track",
    )
    parser.add_argument(
        "--area",
        metavar="X1,Y1,X2,Y2",
        help="the part of the map to show, in meters (default: around the tracks "
        "and the cameras)",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="of the inputs")
    args = parser.parse_args()

    cameras = [
        ("/" + cam_id, cam_id, video) for cam_id, video in map(_pair, args.camera)
    ]
    lines: dict[tuple[str, int], dict[str, Any]] = {}
    for raw in sys.stdin:
        sys.stdout.write(raw)
        sys.stdout.flush()
        line = json.loads(raw)
        shm = line.get("memory", {}).get("shm_name")
        if shm is not None and "pts_ns" in line:
            lines[(shm, round(line["pts_ns"] / 1e9 * args.fps))] = line

    # Where and when each id was seen, by camera
    seen: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    places: list[tuple[float, str | None, float, float]] = []  # time, id, x, y
    for (shm, _), line in lines.items():
        time = line["pts_ns"] / 1e9
        for det in line.get("detections", []):
            if "world" not in det:
                continue
            name = label(det)
            places.append((time, name, *det["world"]))
            if name is not None:
                seen[name][shm].append(time)
    for name in sorted(seen, key=lambda g: min(min(t) for t in seen[g].values())):
        spans = ", ".join(
            f"{shm} {min(times):.1f}–{max(times):.1f} s"
            for shm, times in sorted(seen[name].items(), key=lambda kv: min(kv[1]))
        )
        print(f"{name}: {spans}", file=sys.stderr)
    places.sort(key=lambda p: p[0])
    if not places:
        print("review.py: no detection on the floor, no video", file=sys.stderr)
        return

    with open(args.calibration) as file:
        sensors = {s["id"]: s for s in json.load(file)["sensors"]}
    centers = {}
    for _, cam_id, _ in cameras:
        e = np.array(sensors[cam_id]["extrinsicMatrix"], float)
        centers[cam_id] = -e[:, :3].T @ e[:, 3]
    if args.area:
        area = tuple(float(n) for n in args.area.split(","))
    else:
        xs = [p[2] for p in places] + [c[0] for c in centers.values()]
        ys = [p[3] for p in places] + [c[1] for c in centers.values()]
        area = (min(xs) - 2, min(ys) - 2, max(xs) + 2, max(ys) + 2)
    height = TILE_H * len(cameras)
    floors = [tuple(float(n) for n in f.split(",")) for f in args.floor]
    floor_map = FloorMap(
        Image.open(args.map),
        sensors[cameras[0][1]],
        (area[0], area[1], area[2], area[3]),
        height,
        floors,
    )
    width = TILE_W + floor_map.image.width
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=14)
    colors = Colors()
    sources = [decoder(video, args.fps) for _, _, video in cameras]

    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        + ["-s", f"{width}x{height}", "-framerate", str(args.fps)]
        + ["-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "25"]
        + [args.output],
        stdin=subprocess.PIPE,
    )
    assert encoder.stdin is not None
    size = TILE_W * TILE_H * 3
    n = 0
    while True:
        tiles = [source.read(size) for source in sources]
        if not any(len(t) == size for t in tiles):
            break
        time = n / args.fps
        canvas = Image.new("RGB", (width, height), (25, 25, 25))
        canvas.paste(floor_map.image, (TILE_W, 0))
        draw = ImageDraw.Draw(canvas)
        for i, ((shm, cam_id, _), tile) in enumerate(zip(cameras, tiles)):
            top = i * TILE_H
            if len(tile) == size:
                frame: NDArray[np.uint8] = np.frombuffer(tile, np.uint8)
                canvas.paste(
                    Image.fromarray(frame.reshape(TILE_H, TILE_W, 3)), (0, top)
                )
            line = lines.get((shm, n), {})
            if "memory" in line:
                frame_h, frame_w = line["memory"]["shape"][:2]
                sx, sy = TILE_W / frame_w, TILE_H / frame_h
            for det in line.get("detections", []):
                if "world" not in det:
                    continue
                name = label(det)
                bx1, by1, bx2, by2 = det["bbox"]
                box = (bx1 * sx, by1 * sy + top, bx2 * sx, by2 * sy + top)
                draw.rectangle(box, outline=colors(name), width=3)
                draw.text(
                    (box[0] + 2, max(top, box[1] - 20)),
                    name or "?",
                    fill=colors(name),
                    font=font,
                    stroke_width=2,
                    stroke_fill=(0, 0, 0),
                )
            draw.text(
                (6, top + 4),
                cam_id,
                fill=(255, 255, 255),
                font=font,
                stroke_width=2,
                stroke_fill=(0, 0, 0),
            )
            # The camera on the map
            mx, my = floor_map.on_map(*centers[cam_id][:2])
            draw.rectangle(
                (TILE_W + mx - 6, my - 6, TILE_W + mx + 6, my + 6), fill=(255, 0, 255)
            )
            draw.text(
                (TILE_W + mx + 9, my - 9),
                cam_id[-1],
                fill=(255, 0, 255),
                font=font,
                stroke_width=2,
                stroke_fill=(0, 0, 0),
            )
            draw.line([(0, top), (TILE_W, top)], fill=(25, 25, 25), width=2)
        draw.text(
            (width - 100, 6),
            f"{time:5.1f} s",
            fill=(255, 255, 255),
            font=font,
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )

        # The trails of the last seconds, and each id where it was last seen
        trails: dict[str | None, list[tuple[float, float]]] = defaultdict(list)
        last: dict[str, tuple[float, float, float]] = {}
        for t, name, x, y in places:
            if t > time + 0.5 / args.fps:
                break
            if name is not None:
                last[name] = (t, x, y)
            if time - TRAIL_S <= t:
                mx, my = floor_map.on_map(x, y)
                trails[name].append((mx + TILE_W, my))
        for name, (t, x, y) in last.items():
            # An id unseen for a while: hollow, where it was last seen
            if 1.0 < time - t < UNSEEN_S and later(places, name, time):
                mx, my = floor_map.on_map(x, y)
                mx += TILE_W
                draw.ellipse(
                    (mx - 9, my - 9, mx + 9, my + 9), outline=colors(name), width=3
                )
                draw.text(
                    (mx + 12, my - 10),
                    f"{name}  unseen {time - t:.0f} s",
                    fill=colors(name),
                    font=font,
                    stroke_width=2,
                    stroke_fill=(0, 0, 0),
                )
        for name, points in trails.items():
            r = 2 if name is None else 3
            for mx, my in points:
                draw.ellipse((mx - r, my - r, mx + r, my + r), fill=colors(name))
            if name is not None:
                mx, my = points[-1]
                draw.ellipse((mx - 7, my - 7, mx + 7, my + 7), outline=colors(name))
                draw.text(
                    (mx + 9, my - 10),
                    name,
                    fill=colors(name),
                    font=font,
                    stroke_width=2,
                    stroke_fill=(0, 0, 0),
                )
        draw.text(
            (TILE_W + 8, height - 22),
            "map: NVIDIA PhysicalAI-SmartSpaces, Warehouse_018 (CC BY 4.0)",
            fill=GRAY,
            font=small,
        )
        encoder.stdin.write(canvas.tobytes())
        n += 1
    encoder.stdin.close()
    encoder.wait()
    print(f"review.py: wrote {args.output}", file=sys.stderr)


def _pair(spec: str) -> tuple[str, str]:
    cam_id, _, video = spec.partition("=")
    return cam_id, video


def label(det: dict[str, Any]) -> str | None:
    """A tracked detection's class and id, like vpipe-view's: forklift #2."""
    if "track_id" not in det:
        return None
    return f"{det['class']} #{det['track_id']}"


def later(
    places: list[tuple[float, str | None, float, float]], name: str, time: float
) -> bool:
    """Whether an id is seen again after a time: it is unseen, not gone."""
    return any(g == name and t > time for t, g, _, _ in places)


if __name__ == "__main__":
    try:
        main()
    except (BrokenPipeError, KeyboardInterrupt):
        sys.exit(0)
