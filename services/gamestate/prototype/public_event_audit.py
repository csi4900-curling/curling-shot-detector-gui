"""Verify saved observation streams cover the exact requested frame grid."""
import math


def verify_scan(events, observations):
    if events['status'] != 'development_complete_event_stage':
        raise ValueError('Event stage is not finalized')
    fps = events['source_fps']
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid source_fps in events metadata')
    step = events['sample_step_frames']
    if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
        raise ValueError('Invalid sample_step_frames in events metadata')
    interval = events.get('source_interval_s')
    if (not isinstance(interval, (list, tuple)) or len(interval) != 2
            or any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) for t in interval)):
        raise ValueError('Invalid source_interval_s in events metadata')
    first, stop = [round(t * fps) for t in interval]
    expected = range(first, stop, step)
    if len(expected) == 0:
        raise ValueError('Empty expected sampling grid')
    obs_iter = iter(observations)
    count = 0
    for expected_frame, row in zip(expected, obs_iter):
        if isinstance(row.get('frame_index'), bool) or row.get('frame_index') != expected_frame:
            raise ValueError('Incomplete scan: unexpected sampled frame')
        time_s = row.get('time_s')
        if isinstance(time_s, bool) or not isinstance(time_s, (int, float)) or not math.isfinite(time_s) or abs(time_s - expected_frame / fps) > 1e-9:
            raise ValueError('Source time does not match frame index')
        count += 1
    if count != len(expected) or count != events['sampled_frames'] or next(obs_iter, None) is not None:
        raise ValueError('Incomplete scan: saved frame coverage differs from requested interval')
    return dict(expected_sampled_frames=len(expected), verified_sampled_frames=count,
                source_interval_s=events['source_interval_s'], complete_requested_scan=True)
