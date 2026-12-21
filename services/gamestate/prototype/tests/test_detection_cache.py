import json
from pathlib import Path
import pytest
from prototype.detection_cache import DetectionCache, digest, verify_committed_prefix


def cache(tmp_path, *, model=None):
    model = {'weights': 'w'} if model is None else model
    (tmp_path/'protocol.json').write_text(json.dumps({'source_sha256':'s','model':model,'opencv_build_sha256':'d',
        'code_sha256':{'stone_detector.py':digest(Path(__file__).parents[1]/'stone_detector.py')}}))
    (tmp_path/'config.json').write_text(json.dumps({'detector_confidence':.1}))
    (tmp_path/'events.json').write_text(json.dumps({'status':'development_complete_event_stage'}))
    (tmp_path/'observations.jsonl').write_text(''.join(json.dumps({'frame_index':i,'time_s':i/30,'detections':[{'test':i}],'detector_wall_seconds':2.})+'\n' for i in [5,8]))
    return DetectionCache(tmp_path,source_sha256='s',model=model,confidence=.1,decoder_sha256='d')


def test_exact_frame_lookup_and_runtime_accounting(tmp_path):
    c=cache(tmp_path)
    assert c.get(4) is None
    assert c.get(5)['detections']==[{'test':5}]
    assert c.get(6) is None
    assert c.get(8)['wall_seconds']==0
    assert c.get(9) is None
    assert c.reused==2 and c.prior_detector_seconds==4
    c.close()


def test_changed_model_is_not_reused(tmp_path):
    c=cache(tmp_path);c.close()
    with pytest.raises(ValueError,match='model/runtime mismatch'):
        DetectionCache(tmp_path,source_sha256='s',model={'weights':'other'},confidence=.1,decoder_sha256='d')


def test_model_dict_int_and_str_keys_normalize_equally(tmp_path):
    c=cache(tmp_path, model={'classes': {'2': 'b', '10': 'a'}})
    c.close()
    c2=DetectionCache(tmp_path,source_sha256='s',model={'classes': {2: 'b', 10: 'a'}},confidence=.1,decoder_sha256='d')
    c2.close()


def test_full_cache_requires_finalized_events_json(tmp_path):
    c=cache(tmp_path);c.close()
    (tmp_path/'events.json').write_text(json.dumps({'status':'running'}))
    with pytest.raises(ValueError,match='not finalized'):
        DetectionCache(tmp_path,source_sha256='s',model={'weights':'w'},confidence=.1,decoder_sha256='d')
    (tmp_path/'events.json').unlink()
    with pytest.raises(ValueError,match='completed events.json'):
        DetectionCache(tmp_path,source_sha256='s',model={'weights':'w'},confidence=.1,decoder_sha256='d')


def test_cache_rejects_invalid_row_types(tmp_path):
    c=cache(tmp_path);c.close()
    for bad_row, match in [
        ({'frame_index': True, 'time_s': 0.1, 'detections': []}, 'strictly increasing'),
        ({'frame_index': 5, 'time_s': None, 'detections': []}, 'finite numeric time_s'),
        ({'frame_index': 5, 'time_s': float('nan'), 'detections': []}, 'finite numeric time_s'),
        ({'frame_index': 5, 'time_s': 0.1, 'detections': 'bad'}, 'detections list'),
    ]:
        (tmp_path/'observations.jsonl').write_text(json.dumps(bad_row)+'\n')
        with pytest.raises(ValueError,match=match):
            DetectionCache(tmp_path,source_sha256='s',model={'weights':'w'},confidence=.1,decoder_sha256='d')


def test_cache_mutation_is_detected(tmp_path):
    c=cache(tmp_path)
    with (tmp_path/'observations.jsonl').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='changed during run'):c.close()


def prefix(tmp_path):
    c=cache(tmp_path);c.close()
    (tmp_path/'events.json').unlink()
    protocol=json.loads((tmp_path/'protocol.json').read_text())
    protocol.update(source_fps=30,source_interval_s=[5/30,1.],sample_step_frames=3)
    (tmp_path/'protocol.json').write_text(json.dumps(protocol))
    rows=[{'frame_index':i,'time_s':i/30,'detections':[],'detector_wall_seconds':2.} for i in [5,8]]
    (tmp_path/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows)+'{"uncommitted":')
    (tmp_path/'progress.json').write_text(json.dumps({'samples':2,'source_time_s':8/30}))


def test_resume_ignores_uncommitted_tail_and_falls_through_to_fresh_detection(tmp_path):
    prefix(tmp_path)
    c=DetectionCache(tmp_path,source_sha256='s',model={'weights':'w'},confidence=.1,decoder_sha256='d',prefix_samples=2)
    assert c.get(5)['reused_from_cache'] and c.get(8)['reused_from_cache']
    assert c.get(11) is None
    assert c.reused==2
    assert not c.provenance['committed_prefix']['complete_requested_scan']
    c.close()


def test_resume_rejects_changed_progress_and_missing_committed_frames(tmp_path):
    prefix(tmp_path)
    with pytest.raises(ValueError,match='prefix changed'):
        DetectionCache(tmp_path,source_sha256='s',model={'weights':'w'},confidence=.1,decoder_sha256='d',prefix_samples=1)
    p=tmp_path/'observations.jsonl';rows=p.read_text().splitlines();p.write_text(rows[0]+'\n')
    with pytest.raises(ValueError,match='Incomplete committed'):
        verify_committed_prefix(tmp_path)


def test_verify_committed_prefix_checks_phase_and_committed_samples(tmp_path):
    prefix(tmp_path)
    (tmp_path/'progress.json').write_text(json.dumps({'phase':'geometry','samples':2,'source_time_s':8/30}))
    with pytest.raises(ValueError,match='not a committed detection prefix'):
        verify_committed_prefix(tmp_path)
    (tmp_path/'progress.json').write_text(json.dumps({'phase':'detection','samples':2,'source_time_s':8/30}))
    assert verify_committed_prefix(tmp_path)['verified_sampled_frames']==2
    (tmp_path/'progress.json').write_text(json.dumps({'phase':'geometry','samples':1,'detection_committed_samples':2,'source_time_s':8/30}))
    assert verify_committed_prefix(tmp_path)['verified_sampled_frames']==2
