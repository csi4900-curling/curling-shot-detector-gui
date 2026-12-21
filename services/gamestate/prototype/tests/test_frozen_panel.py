"""Frozen panel detection against a recording whose dead camera is known by construction."""
import cv2
import numpy as np

from prototype.frozen_panel import scan

WIDTH, HEIGHT, FPS = 320, 180, 5
SECONDS = 70


def write_video(path, *, right_frozen_from=None, right_frozen_to=None):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (WIDTH, HEIGHT))
    rng = np.random.default_rng(7)
    frozen_frame = np.full((HEIGHT, WIDTH // 2, 3), 90, np.uint8)
    frozen_frame[40:120, 30:110] = 200
    for index in range(SECONDS * FPS):
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        # Left half: content that changes every frame, like live play.
        left = rng.integers(0, 255, (HEIGHT, WIDTH // 2, 3), dtype=np.uint8)
        frame[:, :WIDTH // 2] = left
        # Right half: live outside the frozen stretch, a still picture inside it.
        t = index / FPS
        frozen = (right_frozen_from is not None and right_frozen_from <= t < right_frozen_to)
        frame[:, WIDTH // 2:] = frozen_frame if frozen else rng.integers(
            0, 255, (HEIGHT, WIDTH // 2, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_live_panels_report_no_frozen_interval(tmp_path):
    video = tmp_path / 'live.mp4'
    write_video(video)
    report = scan(video)
    assert report['panels']['left']['frozen_intervals'] == []
    assert report['panels']['right']['frozen_intervals'] == []


def test_dead_right_camera_is_reported_with_its_interval(tmp_path):
    video = tmp_path / 'frozen.mp4'
    write_video(video, right_frozen_from=20, right_frozen_to=60)
    report = scan(video)
    assert report['panels']['left']['frozen_intervals'] == []
    intervals = report['panels']['right']['frozen_intervals']
    assert len(intervals) == 1
    assert intervals[0]['start_s'] <= 32 and intervals[0]['end_s'] >= 50
    assert intervals[0]['seconds'] >= 20


def test_a_still_picture_with_moving_overlay_is_still_frozen(tmp_path):
    """The failure that a consecutive-frame test misses: a still image under live graphics."""
    writer = cv2.VideoWriter(str(tmp_path / 'overlay.mp4'),
                             cv2.VideoWriter_fourcc(*'mp4v'), FPS, (WIDTH, HEIGHT))
    rng = np.random.default_rng(3)
    base = rng.integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    for index in range(SECONDS * FPS):
        frame = base.copy()
        # A small element changes every frame, as a clock or ticker would.
        frame[5:15, 5 + (index % 20):15 + (index % 20)] = 255
        writer.write(frame)
    writer.release()
    report = scan(tmp_path / 'overlay.mp4')
    for panel in ('left', 'right'):
        assert report['panels'][panel]['frozen_intervals'], panel


def test_ffmpeg_failure_raises_runtime_error_with_stderr(tmp_path):
    import pytest
    missing = tmp_path / 'does_not_exist.mp4'
    with pytest.raises(RuntimeError, match='ffmpeg failed'):
        scan(missing)


def test_non_unit_fps_scales_timestamps_and_accounts_for_baseline_onset(tmp_path):
    video = tmp_path / 'frozen_fps2.mp4'
    write_video(video, right_frozen_from=20, right_frozen_to=60)
    report = scan(video, fps=2, baseline_seconds=10, min_seconds=30)
    assert report['fps'] == 2
    assert report['panels']['left']['frozen_intervals'] == []
    intervals = report['panels']['right']['frozen_intervals']
    assert len(intervals) == 1
    assert 19.0 <= intervals[0]['start_s'] <= 21.0
    assert 59.0 <= intervals[0]['end_s'] <= 61.0
    assert 38.0 <= intervals[0]['seconds'] <= 42.0


def test_freeze_slightly_longer_than_min_seconds_is_not_dropped_by_baseline_lag(tmp_path):
    video = tmp_path / 'frozen_34s.mp4'
    write_video(video, right_frozen_from=15, right_frozen_to=49)
    report = scan(video, fps=1, baseline_seconds=10, min_seconds=30)
    intervals = report['panels']['right']['frozen_intervals']
    assert len(intervals) == 1
    assert 14.0 <= intervals[0]['start_s'] <= 16.0
    assert 48.0 <= intervals[0]['end_s'] <= 50.0
    assert intervals[0]['seconds'] >= 30.0

    short_video = tmp_path / 'frozen_20s.mp4'
    write_video(short_video, right_frozen_from=15, right_frozen_to=35)
    short_report = scan(short_video, fps=1, baseline_seconds=10, min_seconds=30)
    assert short_report['panels']['right']['frozen_intervals'] == []
