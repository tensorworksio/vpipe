import tasks


def test_tasks_do_not_forward_stdin() -> None:
    # invoke crashes on Python 3.14 when it forwards a key press (see tasks/__init__.py)
    assert tasks.ns.configuration()["run"]["in_stream"] is False
