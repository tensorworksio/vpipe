import os
from pathlib import Path

from conftest import Arena

from tasks import shm
from vpipe import shm_dir


def test_parse_lsof_keeps_the_arenas_of_shm_dir() -> None:
    directory = Path("/private/var/folders/xy/T")
    out = "\n".join(
        [
            "p100",
            "cvpipe-source",
            "ftxt",
            f"n{directory}/vpipe_cam1",
            "f3",
            f"n{directory}/other.lock",
            "p200",
            "cpython3.14",
            "ftxt",
            f"n{directory}/vpipe_cam1",
            "ftxt",
            "n/usr/lib/dyld",
            f"p{os.getpid()}",
            "cpytest",
            "ftxt",
            f"n{directory}/vpipe_cam1",
        ]
    )
    assert shm._parse_lsof(out, directory) == {
        "vpipe_cam1": ["100 vpipe-source", "200 python3.14"],
        "other.lock": ["100 vpipe-source"],
    }


def test_shm_report_lists_the_arena(arena: Arena) -> None:
    report = shm._shm_report()
    assert report.startswith(f"{shm_dir()}:")
    row = next(line for line in report.splitlines() if arena.name in line)
    # Only this process maps it, and the report leaves itself out
    assert f"{arena.num_slots:>5}    0" in row
    assert "stale" in row
