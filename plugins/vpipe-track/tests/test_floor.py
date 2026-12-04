"""vpipe-track --calibration: cameras of a calibration.json, and tracking on the floor.

The scene: two cameras that look straight down from 5 m, 4 m apart along x, over a
floor where z = 0. At 1920x1080, each sees 9.6 m x 5.4 m of it: camera A from
x = -4.8 to 4.8, camera B from -0.8 to 8.8, and both from y = -2.7 to 2.7.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vpipe import Detection, Meta, ProtocolError
from vpipe_track import SOURCE_TIMEOUT, TrackPlugin
from vpipe_track.calibration import Camera, inside_polygon, load_calibration
from vpipe_track.floor import FloorOptions, FloorTracker, Track

K = [[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]]
# World to camera: x along x, y against y, looking down z
ROTATION = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
CENTERS = {"CamA": (0.0, 0.0, 5.0), "CamB": (4.0, 0.0, 5.0)}
SIZE = (1920, 1080)
HEIGHT = 1.8  # of a person, the class the tests track


def sensor(camera_id: str, focal: float = 1000.0, **extra: Any) -> dict[str, Any]:
    translation = -ROTATION @ np.array(CENTERS[camera_id])
    k = np.array(K)
    k[0, 0] = k[1, 1] = focal
    return {
        "type": "camera",
        "id": camera_id,
        "attributes": [
            {"name": "frameWidth", "value": str(SIZE[0])},
            {"name": "frameHeight", "value": str(SIZE[1])},
        ],
        "intrinsicMatrix": k.tolist(),
        "extrinsicMatrix": np.column_stack([ROTATION, translation]).tolist(),
        **extra,
    }


def write(path: Path, *sensors: dict[str, Any]) -> str:
    sensors = sensors or (sensor("CamA"), sensor("CamB"))
    path.write_text(json.dumps({"version": "1.0", "sensors": list(sensors)}))
    return str(path)


@pytest.fixture
def cameras(tmp_path: Path) -> dict[str, Camera]:
    return load_calibration(write(tmp_path / "calibration.json"))


def box_at(camera: Camera, x: float, y: float, size: float = 100) -> list[float]:
    """The box that `camera` sees around a person at (x, y): centered on the
    person's middle, at half their height."""
    u, v = camera.project(np.array([[x, y, HEIGHT / 2]]))[0]
    return [u - size / 2, v - size, u + size / 2, v + size]


def person(camera: Camera, x: float, y: float = 0.0) -> Detection:
    return {"class": "person", "score": 0.9, "bbox": box_at(camera, x, y)}


def floor_tracker(cameras: dict[str, Camera], **options: Any) -> FloorTracker:
    return FloorTracker(
        list(cameras.values()),
        FloorOptions(heights={"person": HEIGHT}, sigmas={"person": 0.3}, **options),
    )


# --- The cameras ----------------------------------------------------------------


def test_a_pinhole_camera_places_a_pixel_back_at_its_height(
    cameras: dict[str, Camera],
) -> None:
    camera = cameras["CamA"]
    world = np.array([[1.0, 2.0, 0.9], [-3.0, -1.0, 0.0]])

    uv = camera.project(world)

    # 1 m right and 2 m up, seen from 4.1 m above
    assert uv[0] == pytest.approx([960 + 1000 / 4.1, 540 - 2000 / 4.1])
    assert camera.to_world(uv[:1], 0.9) == pytest.approx(world[:1])
    assert camera.to_world(uv[1:], 0.0) == pytest.approx(world[1:])


def test_what_a_camera_cant_see_is_nan(cameras: dict[str, Camera]) -> None:
    camera = cameras["CamA"]
    # Above the camera: behind it
    assert np.isnan(camera.project(np.array([[0.0, 0.0, 6.0]]))).all()
    # Its lines of sight go down: they never reach a plane above it
    assert np.isnan(camera.to_world(np.array([[960.0, 540.0]]), 6.0)).all()


def test_a_homography_places_points_on_the_floor_only(tmp_path: Path) -> None:
    pinhole = load_calibration(write(tmp_path / "pinhole.json"))["CamA"]
    assert pinhole.k is not None and pinhole.rotation is not None
    assert pinhole.translation is not None
    # From the floor (x, y, 1) to the image: K [r1 r2 t]
    homography = pinhole.k @ np.column_stack(
        [pinhole.rotation[:, :2], pinhole.translation]
    )
    floor_only = sensor("CamA", homography=homography.tolist())
    del floor_only["intrinsicMatrix"], floor_only["extrinsicMatrix"]
    camera = load_calibration(write(tmp_path / "h.json", floor_only))["CamA"]
    uv = pinhole.project(np.array([[1.5, -2.0, 0.0]]))

    assert not camera.pinhole
    assert camera.to_world(uv, 0.0) == pytest.approx(np.array([[1.5, -2.0, 0.0]]))
    assert camera.project(np.array([[1.5, -2.0, 0.0]])) == pytest.approx(uv)
    with pytest.raises(ValueError, match="only places points on the floor"):
        camera.to_world(uv, 0.9)


def test_a_camera_sees_its_frame_but_its_margin_and_its_areas(tmp_path: Path) -> None:
    # Its area: x from -1 to 1
    area = [{"x": -1, "y": -3}, {"x": 1, "y": -3}, {"x": 1, "y": 3}, {"x": -1, "y": 3}]
    plain, limited = (
        load_calibration(write(tmp_path / f"{n}.json", s))["CamA"]
        for n, s in enumerate(
            [sensor("CamA"), sensor("CamA", rois=[{"roiCoordinates": area}])]
        )
    )

    def sees(camera: Camera, x: float, margin: float = 0.05) -> bool:
        return camera.sees(np.array([[x, 0.0, 0.0]]), margin)

    assert sees(plain, 0.0) and sees(plain, 4.0)
    # 1900 px: in the frame, but in its 5% margin
    assert not sees(plain, 4.7) and sees(plain, 4.7, margin=0)
    assert not sees(plain, 5.0, margin=0)
    assert sees(limited, 0.5) and not sees(limited, 2.0)


@pytest.mark.parametrize(
    ("data", "error"),
    [
        ({"sensors": "none"}, "no list of sensors"),
        ({"sensors": []}, "no camera"),
        ({"sensors": [{"id": "CamA"}]}, "CamA: neither intrinsicMatrix"),
        (
            {"sensors": [{**sensor("CamA"), "intrinsicMatrix": [[1, 0], [0, 1]]}]},
            "CamA: intrinsicMatrix is not a 3x3 matrix",
        ),
    ],
)
def test_a_bad_calibration_is_rejected(
    tmp_path: Path, data: dict[str, Any], error: str
) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=error):
        load_calibration(str(path))


def test_inside_polygon_follows_the_even_odd_rule() -> None:
    # An L: the corner at (1, 1) is out
    shape = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)]
    assert inside_polygon(0.5, 0.5, shape) and inside_polygon(0.5, 1.5, shape)
    assert not inside_polygon(1.5, 1.5, shape) and not inside_polygon(3, 0.5, shape)


# --- The floor tracker ------------------------------------------------------------


def test_an_object_that_two_cameras_see_is_one_track(
    cameras: dict[str, Camera],
) -> None:
    tracker = floor_tracker(cameras)
    a, b = cameras["CamA"], cameras["CamB"]
    frames = []
    for n in range(5):
        # Where both see: each camera places the person 20 cm from the other
        frames.append([person(a, 2.0 + 0.1 * n)])
        tracker.update(0.2 * n, a, SIZE, frames[-1])
        frames.append([person(b, 2.2 + 0.1 * n)])
        tracker.update(0.2 * n, b, SIZE, frames[-1])

    ids = [frame[0].get("track_id") for frame in frames]
    # Its id on its third detection, then the same in both cameras
    assert ids == [None, None] + [1] * 8
    world = frames[-1][0]["world"]
    assert 2.3 < world[0] < 2.6 and world[1] == pytest.approx(0, abs=0.05)
    assert len(tracker.tracks) == 1


def test_only_the_classes_with_a_height_are_tracked(
    cameras: dict[str, Camera],
) -> None:
    tracker = floor_tracker(cameras)
    car: Detection = {"class": "car", "score": 0.9, "bbox": [0, 0, 10, 10]}
    old: Detection = {**person(cameras["CamA"], 0), "track_id": 9}

    tracker.update(0.0, cameras["CamA"], SIZE, [car, old])

    assert car == {"class": "car", "score": 0.9, "bbox": [0, 0, 10, 10]}
    # A tentative track: its place, but no id yet, nor the one it came with
    assert "track_id" not in old and old["world"] == pytest.approx([0, 0], abs=0.01)


def test_a_frame_of_another_size_than_the_calibration_s_is_scaled(
    cameras: dict[str, Camera],
) -> None:
    tracker = floor_tracker(cameras)
    half = person(cameras["CamA"], 1.0, 1.0)
    half["bbox"] = [v / 2 for v in half["bbox"]]

    tracker.update(0.0, cameras["CamA"], (960, 540), [half])

    assert half["world"] == pytest.approx([1.0, 1.0], abs=0.01)


def test_a_track_waits_where_no_camera_detects_and_keeps_its_id(
    cameras: dict[str, Camera],
) -> None:
    # The cameras detect up to x = 3: further on, a person is missed
    tracker = floor_tracker(cameras, floors=[[(-5, -3), (3, -3), (3, 3), (-5, 3)]])
    a = cameras["CamA"]
    walking = [[person(a, 0.2 * n)] for n in range(14)]  # 1 m/s, up to x = 2.6
    for n, frame in enumerate(walking):
        tracker.update(0.2 * n, a, SIZE, frame)
    # 4 s where no camera detects it: it walks on, out of the floor areas
    for n in range(14, 34):
        tracker.update(0.2 * n, a, SIZE, [])
    # Back, 1.4 m from where it left, and 3.2 m from where it was predicted
    back = [person(a, 1.2)]
    tracker.update(6.8, a, SIZE, back)

    assert walking[-1][0]["track_id"] == 1
    assert back[0]["track_id"] == 1


def test_a_track_ends_where_a_camera_should_detect_it_but_doesnt(
    tmp_path: Path,
) -> None:
    # A wide view, 38 m x 22 m: a track stays in the frame while it waits
    cameras = load_calibration(write(tmp_path / "wide.json", sensor("CamA", 250)))
    tracker = floor_tracker(cameras, max_age=1.0)
    camera = cameras["CamA"]
    for n in range(10):
        tracker.update(0.2 * n, camera, SIZE, [person(camera, 0.0)])
    alive = []
    for n in range(10, 30):
        tracker.update(0.2 * n, camera, SIZE, [])
        alive.append(len(tracker.tracks))

    # Last seen at 1.8 s: missed from then, gone 1 s later
    assert alive[:4] == [1] * 4 and alive[6:] == [0] * 14


def test_accel_sets_how_fast_an_undetected_track_grows_uncertain(
    cameras: dict[str, Camera],
) -> None:
    a = cameras["CamA"]
    spreads = []
    for accel in [1.0, 2.0]:
        tracker = floor_tracker(cameras, accel=accel)
        tracker.update(0.0, a, SIZE, [person(a, 0.0)])
        track = tracker.tracks[0]
        before = track.cov[0, 0]
        track.predict(2.0, tracker.options.accel)
        spreads.append(track.cov[0, 0] - before)

    # Over 2 s, an acceleration of a m/s² moves an object by up to a * 2²/2 m: its
    # variance adds (2 a)², 4 with 1 m/s², and 16 with 2
    assert spreads[1] - spreads[0] == pytest.approx(16 - 4)


def test_a_box_cut_by_the_frame_s_edge_counts_less(cameras: dict[str, Camera]) -> None:
    tracker = floor_tracker(cameras, cut_noise=3.0)
    a = cameras["CamA"]
    whole = person(a, 0.0)
    cut: Detection = {**whole, "bbox": [0.0, *whole["bbox"][1:]]}

    placed = tracker._place(a, SIZE, [whole, cut])

    assert [p.noise for p in placed] == [1.0, 3.0]


def test_a_homography_camera_places_the_bottom_of_the_box(tmp_path: Path) -> None:
    pinhole = load_calibration(write(tmp_path / "pinhole.json"))["CamA"]
    assert pinhole.k is not None and pinhole.rotation is not None
    assert pinhole.translation is not None
    homography = pinhole.k @ np.column_stack(
        [pinhole.rotation[:, :2], pinhole.translation]
    )
    floor_only = sensor("CamA", homography=homography.tolist())
    del floor_only["intrinsicMatrix"], floor_only["extrinsicMatrix"]
    cameras = load_calibration(write(tmp_path / "h.json", floor_only))
    tracker = floor_tracker(cameras)
    # Its feet at (1, 1)
    u, v = pinhole.project(np.array([[1.0, 1.0, 0.0]]))[0]

    placed = tracker._place(cameras["CamA"], SIZE, [person(pinhole, 0.0)])
    feet = tracker._place(
        cameras["CamA"],
        SIZE,
        [{"class": "person", "score": 0.9, "bbox": [u - 50, v - 300, u + 50, v]}],
    )

    assert feet[0].world == pytest.approx([1.0, 1.0]) and feet[0].height == 0
    assert placed[0].height == 0


def test_two_close_tracks_of_a_class_become_one(cameras: dict[str, Camera]) -> None:
    tracker = floor_tracker(cameras, join=0.5)

    def track(x: float) -> Track:
        return Track("person", 0.3, 0.9, np.array([x, 0, 0, 0.0]), np.eye(4), 0, 0)

    older, newer, far = track(0.0), track(0.5), track(3.0)
    tracker.tracks = [older, newer, far]
    tracker._join(0.0)
    assert tracker.tracks == [older, newer, far]
    tracker._join(0.4)
    assert tracker.tracks == [older, newer, far]
    # Within 2.5 standard deviations for 0.5 s: the older one stays
    tracker._join(0.5)
    assert tracker.tracks == [older, far]


# --- Appearance (Re-ID) ----------------------------------------------------------

LOOKS = {"red": [1.0, 0.0, 0.0], "green": [0.0, 1.0, 0.0], "blue": [0.0, 0.0, 1.0]}


def looking(det: Detection, look: str) -> Detection:
    """`det` with the Re-ID embedding of `look`."""
    return {**det, "attributes": {"reid": LOOKS[look]}}


def test_a_detection_goes_to_the_track_it_looks_like(
    cameras: dict[str, Camera],
) -> None:
    a = cameras["CamA"]
    tracker = floor_tracker(cameras, reid="reid")
    # Two people 0.6 m apart, standing: two objects, since they look different
    for n in range(5):
        frame = [looking(person(a, 0.0), "red"), looking(person(a, 0.6), "blue")]
        tracker.update(0.2 * n, a, SIZE, frame)
    assert [d["track_id"] for d in frame] == [1, 2]
    # Each one at the other's place, which the floor alone can't tell
    swapped = [looking(person(a, 0.6), "red"), looking(person(a, 0.0), "blue")]
    tracker.update(1.0, a, SIZE, swapped)

    assert [d["track_id"] for d in swapped] == [1, 2]


def test_without_reid_tracks_ignore_the_embeddings(
    cameras: dict[str, Camera],
) -> None:
    a = cameras["CamA"]
    tracker = floor_tracker(cameras)
    # 1 m apart: closer, two detections of a frame are one object
    for n in range(5):
        frame = [looking(person(a, 0.0), "red"), looking(person(a, 1.0), "blue")]
        tracker.update(0.2 * n, a, SIZE, frame)
    swapped = [looking(person(a, 1.0), "red"), looking(person(a, 0.0), "blue")]
    tracker.update(1.0, a, SIZE, swapped)

    # Each track takes the detection at its place
    assert [d["track_id"] for d in swapped] == [2, 1]
    assert all(t.appearance is None for t in tracker.tracks)


def test_a_track_learns_its_appearance_from_whole_boxes(
    cameras: dict[str, Camera],
) -> None:
    a = cameras["CamA"]
    tracker = floor_tracker(cameras, reid="reid")
    tracker.update(0.0, a, SIZE, [looking(person(a, 0.0), "red")])
    (track,) = tracker.tracks
    assert track.appearance == pytest.approx(LOOKS["red"])

    # A box cut by the frame's edge shows part of its object: it is left out
    whole = person(a, 0.0)
    cut = looking({**whole, "bbox": [0.0, *whole["bbox"][1:]]}, "blue")
    tracker.update(0.2, a, SIZE, [cut])
    assert track.appearance == pytest.approx(LOOKS["red"])

    # A whole one moves it a tenth of the way, and keeps its length at 1
    tracker.update(0.4, a, SIZE, [looking(person(a, 0.0), "blue")])
    expected = np.array([0.9, 0.0, 0.1]) / np.linalg.norm([0.9, 0.0, 0.1])
    assert track.appearance == pytest.approx(expected)


@pytest.mark.parametrize(
    "reid", [None, [], [0.0, 0.0, 0.0], [1.0, "a"], [[1.0], [0.0]], {"x": 1.0}]
)
def test_a_missing_or_bad_embedding_is_ignored(
    cameras: dict[str, Camera], reid: Any
) -> None:
    a = cameras["CamA"]
    tracker = floor_tracker(cameras, reid="reid")
    det = person(a, 0.0)
    if reid is not None:
        det["attributes"] = {"reid": reid}

    (placed,) = tracker._place(a, SIZE, [det])

    assert placed.embedding is None


def test_two_close_tracks_that_look_different_stay_apart(
    cameras: dict[str, Camera],
) -> None:
    tracker = floor_tracker(cameras, join=0.5, reid="reid")

    def track(x: float, look: str) -> Track:
        new = Track("person", 0.3, 0.9, np.array([x, 0, 0, 0.0]), np.eye(4), 0, 0)
        new.appearance = np.array(LOOKS[look])
        return new

    red, blue, red_again = track(0.0, "red"), track(0.3, "blue"), track(0.5, "red")
    tracker.tracks = [red, blue, red_again]
    tracker._join(0.0)
    tracker._join(0.5)

    # Side by side, two people who look different are two people
    assert tracker.tracks == [red, blue]


def ended_red_track(tracker: FloorTracker, camera: Camera) -> None:
    """A person in red, tracked for 2 s, then missed until their track ends."""
    for n in range(10):
        tracker.update(0.2 * n, camera, SIZE, [looking(person(camera, 0.0), "red")])
    for n in range(10, 30):
        tracker.update(0.2 * n, camera, SIZE, [])
    assert not tracker.tracks


@pytest.fixture
def wide(tmp_path: Path) -> dict[str, Camera]:
    """A wide view, 38 m x 22 m: a track stays in the frame while it waits."""
    return load_calibration(write(tmp_path / "wide.json", sensor("CamA", 250)))


def test_a_new_track_that_looks_like_an_ended_one_takes_back_its_id(
    wide: dict[str, Camera],
) -> None:
    camera = wide["CamA"]
    tracker = floor_tracker(wide, max_age=1.0, reid="reid")
    ended_red_track(tracker, camera)

    # Back 4 m further, with someone in blue
    frames = [
        [looking(person(camera, 4.0), "red"), looking(person(camera, -4.0), "blue")]
        for _ in range(3)
    ]
    for n, frame in enumerate(frames):
        tracker.update(6.0 + 0.2 * n, camera, SIZE, frame)

    assert [d["track_id"] for d in frames[-1]] == [1, 2]


def test_an_ended_track_is_forgotten_after_reid_age(
    wide: dict[str, Camera],
) -> None:
    camera = wide["CamA"]
    tracker = floor_tracker(wide, max_age=1.0, reid="reid", reid_age=10.0)
    ended_red_track(tracker, camera)
    frames = [[looking(person(camera, 4.0), "red")] for _ in range(3)]
    for n, frame in enumerate(frames):
        tracker.update(20.0 + 0.2 * n, camera, SIZE, frame)

    assert frames[-1][0]["track_id"] == 2


# --- The plugin -------------------------------------------------------------------


def frame_line(
    arena: str, time_s: float, detections: list[Detection], size: tuple[int, int] = SIZE
) -> Meta:
    return {
        "frame_id": round(time_s * 5),
        "pts_ns": round(time_s * 1e9),
        "memory": {"shm_name": arena, "slot_id": 0, "shape": [size[1], size[0], 3]},
        "detections": detections,
    }


class Clock:
    """A clock that the tests move: the time since each source's last line."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def written() -> list[Meta]:
    """The lines the plugin writes."""
    return []


@pytest.fixture
def plugin(tmp_path: Path, clock: Clock, written: list[Meta]) -> TrackPlugin:
    path = write(tmp_path / "calibration.json")
    plugin = TrackPlugin.from_argv(
        ["--calibration", path, "--height", "person=1.8", "--sigma", "person=0.3"]
    )
    plugin._clock = clock
    plugin.emit = lambda meta: written.append(meta)  # type: ignore[method-assign]
    return plugin


def _out(plugin: TrackPlugin, meta: Meta) -> list[Meta]:
    out = plugin.process_meta(meta)
    assert isinstance(out, list)
    return out


def _times(lines: list[Meta]) -> list[tuple[str, float]]:
    return [(m["memory"]["shm_name"], m["pts_ns"] / 1e9) for m in lines]


def test_the_frames_of_the_sources_are_tracked_in_the_order_of_their_times(
    plugin: TrackPlugin, written: list[Meta]
) -> None:
    a, b = plugin.cameras["CamA"], plugin.cameras["CamB"]
    out = []
    # Camera B's first frame comes once camera A has run ahead
    for meta in [
        frame_line("/CamA", 0.0, [person(a, 2.0)]),
        frame_line("/CamA", 0.2, [person(a, 2.0)]),
        frame_line("/CamB", 0.0, [person(b, 2.0)]),
        frame_line("/CamA", 0.4, [person(a, 2.0)]),
        frame_line("/CamA", 0.6, [person(a, 2.0)]),
        frame_line("/CamB", 0.2, [person(b, 2.0)]),
        frame_line("/CamB", 0.4, [person(b, 2.0)]),
    ]:
        # Written with emit, as the thread that checks the lines held does
        assert _out(plugin, meta) == []
        out.append(_times(written))
        written.clear()

    # Until B shows up, A's lines pass at once. Then each line waits for a line
    # of the other source, and the oldest one goes first
    assert out == [
        [("/CamA", 0.0)],
        [("/CamA", 0.2)],
        [],
        [("/CamB", 0.0)],
        [],
        [("/CamB", 0.2)],
        [("/CamA", 0.4), ("/CamB", 0.4)],
    ]
    plugin.finish()
    assert _times(written) == [("/CamA", 0.6)]
    track_ids = {d.get("track_id") for m in written for d in m["detections"]}
    assert track_ids == {1}


def test_a_source_that_stops_doesn_t_hold_the_others_back(
    plugin: TrackPlugin, clock: Clock, written: list[Meta]
) -> None:
    _out(plugin, frame_line("/CamB", 0.0, []))
    for n in range(3):
        _out(plugin, frame_line("/CamA", 0.2 * n, []))
    assert _times(written) == [("/CamB", 0.0)]

    # Camera B sent nothing for SOURCE_TIMEOUT: camera A's lines no longer wait,
    # even while no line comes, when the thread checks them
    clock.now = SOURCE_TIMEOUT
    plugin._track_ready()
    assert len(written) == 4
    _out(plugin, frame_line("/CamA", 0.6, []))
    assert len(written) == 5


def test_a_source_without_a_camera_passes_untracked(
    plugin: TrackPlugin, capsys: pytest.CaptureFixture[str]
) -> None:
    detections: list[Detection] = [
        {"class": "person", "score": 0.9, "bbox": [0, 0, 9, 9]}
    ]
    for n in range(2):
        meta = frame_line("/CamC", 0.2 * n, list(detections))
        assert _out(plugin, meta) == [meta]
        assert meta["detections"] == detections

    err = capsys.readouterr().err
    assert err.count("no camera CamC in the calibration (it has CamA, CamB)") == 1


def test_a_line_without_its_time_fails(plugin: TrackPlugin) -> None:
    meta = frame_line("/CamA", 0.0, [])
    del meta["pts_ns"]
    with pytest.raises(ProtocolError, match="pts_ns is missing"):
        plugin.process_meta(meta)


def test_reid_reads_the_embeddings_of_vpipe_reid(tmp_path: Path) -> None:
    path = write(tmp_path / "calibration.json")
    base = ["--calibration", path, "--height", "person=1.8"]

    plugin = TrackPlugin.from_argv([*base, "--reid"])
    assert plugin.floor is not None and plugin.floor.options.reid == "reid"
    plugin = TrackPlugin.from_argv([*base, "--reid", "look", "--reid-thresh", "0.6"])
    assert plugin.floor is not None and plugin.floor.options.reid == "look"
    assert plugin.floor.options.reid_thresh == 0.6
    plugin = TrackPlugin.from_argv(base)
    assert plugin.floor is not None and plugin.floor.options.reid is None


def test_the_time_of_live_cameras_is_when_their_frames_were_read(
    tmp_path: Path,
) -> None:
    path = write(tmp_path / "calibration.json")
    plugin = TrackPlugin.from_argv(
        ["--calibration", path, "--height", "person=1.8", "--time", "timestamp_ns"]
    )
    meta = frame_line("/CamA", 0.0, [person(plugin.cameras["CamA"], 0)])
    meta["timestamp_ns"] = 1_700_000_000_000_000_000
    plugin.emit = lambda meta: None  # type: ignore[method-assign]

    _out(plugin, meta)

    assert plugin.floor is not None and plugin.floor.tracks[0].time == 1.7e9


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        (["--calibration", "{}"], "--calibration needs --height"),
        (["--height", "person=1.8"], "--height, --floor and --reid need --calib"),
        (["--reid"], "--height, --floor and --reid need --calibration"),
    ],
)
def test_the_floor_options_go_together(
    tmp_path: Path, argv: list[str], error: str, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [a.replace("{}", write(tmp_path / "c.json")) for a in argv]
    with pytest.raises(SystemExit) as exit_info:
        TrackPlugin.from_argv(argv)
    # A usage error, as for a bad value: the usage, then the message
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("usage: ")
    assert f"error: {error}" in err


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        (["--height", "person"], "is not CLASS=METERS"),
        (["--height", "person=-1"], "is not CLASS=METERS"),
        (["--floor", "0,0,1"], "is not X1,Y1,X2,Y2"),
        (["--reid-thresh", "2"], "is not a similarity in [-1, 1]"),
    ],
)
def test_floor_options_are_checked(
    argv: list[str], error: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        TrackPlugin.from_argv(argv)
    assert error in capsys.readouterr().err
