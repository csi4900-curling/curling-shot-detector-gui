"""Frozen camera panel detection for split-screen recordings.

A dead camera in a broadcast is not byte-identical frame to frame: scoreboard graphics, clocks
and compression still change, so comparing consecutive frames misses the freeze entirely.
This compares each sampled frame with the one BASELINE_SECONDS earlier, per panel, and reports
the intervals where a panel's picture does not change.

The result is evidence about the source file. Nothing here inspects detections, tracking or
geometry, and no pipeline output is read.
"""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from collections import deque

import numpy as np

SAMPLE_FPS = 1
FRAME_WIDTH = 320
FRAME_HEIGHT = 180
BASELINE_SECONDS = 10
FROZEN_THRESHOLD = 3.0
MIN_FROZEN_SECONDS = 30
PANELS = ('left', 'right')


def _frames(path, *, fps, width, height):
    """Yield downscaled greyscale frames sampled at `fps`."""
    command = ['ffmpeg', '-v', 'error', '-i', str(path),
               '-vf', f'fps={fps},scale={width}:{height},format=gray',
               '-f', 'rawvideo', '-']
    with tempfile.TemporaryFile() as stderr_file:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr_file)
        try:
            while True:
                buffer = process.stdout.read(width * height)
                if len(buffer) < width * height:
                    break
                yield np.frombuffer(buffer, np.uint8).reshape(height, width).astype(np.int16)
        finally:
            process.stdout.close()
            process.wait()
        if process.returncode != 0:
            stderr_file.seek(0)
            detail = stderr_file.read().decode('utf-8', errors='replace').strip()
            raise RuntimeError(f'ffmpeg failed (exit code {process.returncode}): {detail}')


def _runs(series, *, threshold, min_samples, offset=0):
    """Intervals where `series` stays below `threshold` for at least `min_samples`."""
    found = []
    start = None
    for index, value in enumerate(series):
        if value < threshold:
            if start is None:
                start = index
        elif start is not None:
            if index - start >= min_samples:
                found.append((start + offset, index + offset))
            start = None
    if start is not None and len(series) - start >= min_samples:
        found.append((start + offset, len(series) + offset))
    return found


def scan(path, *, baseline_seconds=BASELINE_SECONDS, threshold=FROZEN_THRESHOLD,
         min_seconds=MIN_FROZEN_SECONDS, fps=SAMPLE_FPS):
    """Measure frozen intervals per panel on a source recording.

    Returns ``{'samples', 'fps', 'baseline_seconds', 'threshold', 'min_seconds', 'panels'}``
    where each panel holds the intervals in seconds and the mean change measured inside them.
    """
    for name, val in (('fps', fps), ('baseline_seconds', baseline_seconds), ('min_seconds', min_seconds)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
            raise ValueError(f'{name} must be a positive finite number')
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError('threshold must be a nonnegative finite number')

    baseline_samples = max(1, round(baseline_seconds * fps))
    min_total_samples = max(1, round(min_seconds * fps))
    # Comparing frame k against frame k - baseline_samples first drops below
    # threshold baseline_samples after freeze onset; a continuous low-delta run
    # [i_start, i_end) therefore proves the panel was frozen across sample
    # indices [i_start, i_end + baseline_samples).
    min_run_samples = max(1, min_total_samples - baseline_samples)

    half = FRAME_WIDTH // 2
    recent = deque(maxlen=baseline_samples + 1)
    change = {panel: [] for panel in PANELS}
    samples = 0
    for frame in _frames(path, fps=fps, width=FRAME_WIDTH, height=FRAME_HEIGHT):
        recent.append(frame)
        samples += 1
        if len(recent) <= baseline_samples:
            continue
        delta = np.abs(frame - recent[0])
        change['left'].append(float(delta[:, :half].mean()))
        change['right'].append(float(delta[:, half:].mean()))

    panels = {}
    for panel in PANELS:
        series = np.asarray(change[panel])
        intervals = []
        if series.size:
            for i_start, i_end in _runs(series, threshold=threshold,
                                        min_samples=min_run_samples, offset=0):
                start_s = round(i_start / fps, 6)
                end_s = round((i_end + baseline_samples) / fps, 6)
                window = series[i_start:i_end]
                intervals.append({'start_s': start_s, 'end_s': end_s,
                                  'seconds': round(end_s - start_s, 6),
                                  'mean_change': round(float(window.mean()), 4)})
        panels[panel] = {
            'median_change': round(float(np.median(series)), 4) if series.size else None,
            'frozen_intervals': intervals,
        }
    return {'samples': samples, 'fps': fps, 'baseline_seconds': baseline_seconds,
            'threshold': threshold, 'min_seconds': min_seconds, 'panels': panels}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print('usage: python -m prototype.frozen_panel <video>')
        return 2
    report = scan(argv[0])
    print(f'samples={report["samples"]} baseline={report["baseline_seconds"]}s '
          f'threshold={report["threshold"]}')
    for panel in PANELS:
        data = report['panels'][panel]
        print(f'{panel}: median {report["baseline_seconds"]}s change={data["median_change"]} '
              f'frozen_intervals={len(data["frozen_intervals"])}')
        for interval in data['frozen_intervals']:
            print(f'   {interval["start_s"]}s - {interval["end_s"]}s '
                  f'({interval["seconds"] / 60:.1f} min) mean change={interval["mean_change"]}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
