"""The cameras of a calibration.json, in the format of NVIDIA Metropolis.

The format that NVIDIA's multi-camera tools and datasets use (PhysicalAI-SmartSpaces,
the AI City Challenge): a list of `sensors`, each a camera with its `id`, and either

- `intrinsicMatrix` (3x3) and `extrinsicMatrix` (3x4, world to camera), in one world
  frame in meters, with z up and the floor at z = 0: a pinhole camera, which places
  a point of an image on any horizontal plane, or
- `homography` (3x3), from the floor (x, y in meters) to the image: what NVIDIA's
  calibration tool writes. It places a point of an image on the floor only.

Each camera's `attributes` give the size of the frames it was calibrated on
(`frameWidth`, `frameHeight`), and its `rois` the parts of the floor where its
detections can be trusted (`roiCoordinates`, polygons in meters). Lens distortion
isn't part of the format: the frames must be undistorted.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Polygon = list[tuple[float, float]]


@dataclass
class Camera:
    """A calibrated camera: from the world (meters) to its frames' pixels, and
    back."""

    id: str
    # The size of the frames it was calibrated on, or None when the file doesn't
    # say: the frames are then taken as they come
    size: tuple[int, int] | None  # (width, height)
    # A pinhole camera: intrinsic matrix, and world-to-camera rotation and
    # translation
    k: Array | None = None
    rotation: Array | None = None
    translation: Array | None = None
    # Floor (x, y, 1) to image (u, v, w), when only a homography is known
    homography: Array | None = None
    # The parts of the floor where its detections can be trusted (empty: all)
    areas: list[Polygon] = field(default_factory=list)

    @property
    def pinhole(self) -> bool:
        """Whether the camera places points at any height, not only on the
        floor."""
        return self.k is not None

    def project(self, world: Array) -> Array:
        """World points (N, 3) to pixels (N, 2), NaN behind the camera. Without
        the pinhole matrices, the points are taken on the floor (z = 0)."""
        if self.k is not None:
            assert self.rotation is not None and self.translation is not None
            camera = world @ self.rotation.T + self.translation
            uvw = camera @ self.k.T
            in_front = camera[:, 2] > 0
        else:
            assert self.homography is not None
            floor = np.column_stack([world[:, :2], np.ones(len(world))])
            uvw = floor @ self.homography.T
            in_front = uvw[:, 2] > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            uv: Array = uvw[:, :2] / uvw[:, 2:]
        uv[~in_front] = np.nan
        return uv

    def to_world(self, uv: Array, z: float) -> Array:
        """Pixels (N, 2) to the world points (N, 3) they show on the plane at
        height `z`, NaN when the line of sight never reaches it. Without the
        pinhole matrices, `z` must be 0: the floor."""
        if self.k is None:
            if z != 0:
                raise ValueError(
                    f"{self.id}: a homography only places points on the floor"
                )
            assert self.homography is not None
            pixels = np.column_stack([uv, np.ones(len(uv))])
            floor = pixels @ np.linalg.inv(self.homography).T
            with np.errstate(divide="ignore", invalid="ignore"):
                xy = floor[:, :2] / floor[:, 2:]
            return np.column_stack([xy, np.zeros(len(uv))])
        assert self.rotation is not None and self.translation is not None
        center = -self.rotation.T @ self.translation
        pixels = np.column_stack([uv, np.ones(len(uv))])
        rays = np.linalg.solve(self.k, pixels.T).T @ self.rotation
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = (z - center[2]) / rays[:, 2]
        points: Array = center + rays * distance[:, None]
        points[~(distance > 0)] = np.nan
        return points

    def sees(self, world: Array, margin: float) -> bool:
        """Whether every world point (N, 3) is in the camera's frame, `margin` (a
        part of its width and height) away from its edges, and on its areas."""
        if self.size is None:
            raise ValueError(f"{self.id}: the calibration doesn't give its frame size")
        width, height = self.size
        uv = self.project(world)
        mx, my = margin * width, margin * height
        inside = (
            (uv[:, 0] >= mx)
            & (uv[:, 0] <= width - mx)
            & (uv[:, 1] >= my)
            & (uv[:, 1] <= height - my)
        )
        if not bool(inside.all()):
            return False
        return not self.areas or all(
            any(inside_polygon(x, y, area) for area in self.areas)
            for x, y in world[:, :2]
        )


def inside_polygon(x: float, y: float, polygon: Sequence[tuple[float, float]]) -> bool:
    """Whether (x, y) is inside `polygon`, by the even-odd rule."""
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, [*polygon[1:], polygon[0]]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def load_calibration(path: str) -> dict[str, Camera]:
    """The cameras of a calibration.json, by id. Raises ValueError, naming the
    file and the sensor, when one isn't usable."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: {error}") from None
    sensors = data.get("sensors") if isinstance(data, dict) else None
    if not isinstance(sensors, list):
        raise ValueError(f"{path}: no list of sensors")
    cameras = {}
    for sensor in sensors:
        if not isinstance(sensor, dict) or sensor.get("type", "camera") != "camera":
            continue
        try:
            camera = _camera(sensor)
        except (KeyError, TypeError, ValueError) as error:
            name = sensor.get("id", "a sensor")
            raise ValueError(f"{path}: {name}: {error}") from None
        cameras[camera.id] = camera
    if not cameras:
        raise ValueError(f"{path}: no camera")
    return cameras


def _camera(sensor: dict[str, Any]) -> Camera:
    sensor_id = sensor["id"]
    if not isinstance(sensor_id, str):
        raise TypeError("its id is not a string")
    attributes = {
        a.get("name"): a.get("value")
        for a in sensor.get("attributes", [])
        if isinstance(a, dict)
    }
    size = None
    if "frameWidth" in attributes and "frameHeight" in attributes:
        size = (int(str(attributes["frameWidth"])), int(str(attributes["frameHeight"])))
    areas = [
        [(float(p["x"]), float(p["y"])) for p in roi["roiCoordinates"]]
        for roi in sensor.get("rois", [])
    ]
    if "intrinsicMatrix" in sensor and "extrinsicMatrix" in sensor:
        k = _matrix(sensor["intrinsicMatrix"], (3, 3), "intrinsicMatrix")
        extrinsic = _matrix(sensor["extrinsicMatrix"], (3, 4), "extrinsicMatrix")
        return Camera(
            sensor_id, size, k, extrinsic[:, :3], extrinsic[:, 3], areas=areas
        )
    if "homography" in sensor:
        homography = _matrix(sensor["homography"], (3, 3), "homography")
        return Camera(sensor_id, size, homography=homography, areas=areas)
    raise ValueError("neither intrinsicMatrix and extrinsicMatrix, nor a homography")


def _matrix(value: object, shape: tuple[int, int], name: str) -> Array:
    matrix = np.array(value, dtype=np.float64)
    if matrix.shape != shape or not np.isfinite(matrix).all():
        raise ValueError(f"{name} is not a {shape[0]}x{shape[1]} matrix of numbers")
    return matrix
