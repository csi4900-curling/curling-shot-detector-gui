import json
from types import SimpleNamespace
import numpy as np
import pytest
from prototype.scoreboard_observation import ScoreboardObserver, _load_resumed_observations, parse_totals, scan


def box(x,y,w=20,h=20):return [[x,y],[x+w,y],[x+w,y+h],[x,y+h]]

def read(texts,boxes):return parse_totals(texts,[.99]*len(texts),boxes,['CAN','SWE'])

def test_observed_zero_is_distinct_from_unknown():
    r=read(['TOTAL','CAN','SWE','0'],[box(100,0),box(0,30),box(0,60),box(100,30)])
    assert r['totals']['CAN']['value']==0
    assert r['totals']['SWE']['value'] is None
    assert r['current_end'] is None

def test_occluded_header_does_not_guess_column():
    r=read(['CAN','SWE','6','6'],[box(0,30),box(0,60),box(100,30),box(100,60)])
    assert all(t['value'] is None for t in r['totals'].values())

def test_duplicate_score_observation_is_ambiguous():
    r=read(['TOTAL','CAN','0','1'],[box(100,0),box(0,30),box(100,30),box(100,30)])
    assert r['totals']['CAN']['value'] is None

def test_other_end_column_does_not_become_total():
    r=read(['TOTAL','CAN','5','3'],[box(100,0),box(0,30),box(60,30),box(100,30)])
    assert r['totals']['CAN']['value']==3

def test_missing_team_label_does_not_guess_identity():
    r=read(['TOTAL','6'],[box(100,0),box(100,30)])
    assert r['totals']['CAN']['value'] is None


def test_displayed_marker_does_not_claim_current_physical_end():
    r=read(['END','1','2','CAN','0>'],
           [box(0,0,10,10),box(20,0,10,10),box(40,0,10,10),
            box(0,20,10,10),box(15,20,40,10)])
    assert r['displayed_end']==2
    assert r['current_end'] is None
    assert r['displayed_end_evidence']['team_row']=='CAN'


@pytest.mark.parametrize('token_text', ['1-2', '12:05', '1.5', '²'])
def test_punctuated_or_non_decimal_total_abstains(token_text):
    r = read(['TOTAL', 'CAN', token_text], [box(100, 0), box(0, 30), box(100, 30)])
    assert r['totals']['CAN']['value'] is None


def test_configured_team_labels_are_normalized_for_matching():
    r = parse_totals(
        ['TOTAL', 'USA', 'KORW', '4', '2'],
        [.99] * 5,
        [box(100, 0), box(0, 30), box(0, 60), box(100, 30), box(100, 60)],
        ['U.S.A.', 'kor-w'],
    )
    assert r['totals']['U.S.A.']['value'] == 4
    assert r['totals']['kor-w']['value'] == 2


def test_observer_validates_normalized_team_distinctness_and_onnx_presence(tmp_path):
    empty_dir = tmp_path / 'empty_models'
    empty_dir.mkdir()
    with pytest.raises(ValueError, match='Two distinct'):
        ScoreboardObserver(team_labels=['U.S.A.', 'usa'], model_dir=empty_dir)
    with pytest.raises(ValueError, match='Two distinct'):
        ScoreboardObserver(team_labels=['CAN', '---'], model_dir=empty_dir)
    with pytest.raises(ValueError, match='No ONNX OCR model files'):
        ScoreboardObserver(team_labels=['CAN', 'SWE'], model_dir=empty_dir)


def test_observer_handles_empty_non_none_boxes():
    obs = object.__new__(ScoreboardObserver)
    obs.team_labels = ('CAN', 'SWE')
    obs.crop = (0.0, 0.0, 1.0, 1.0)
    for empty_boxes in ([], np.empty((0, 4, 2))):
        obs.engine = lambda _img, b=empty_boxes: SimpleNamespace(boxes=b, txts=[], scores=[])
        res = obs.observe(np.zeros((20, 20, 3), dtype=np.uint8), 1.0)
        assert res['totals']['CAN']['value'] is None
        assert res['tokens'] == []


def test_resume_truncates_partial_trailing_line_and_rejects_midfile_corruption(tmp_path):
    data = tmp_path / 'observations.jsonl'
    row = json.dumps({'time_s': 0.0, 'wall_seconds': 0.1})
    data.write_text(row + '\n{"truncated": 1')
    loaded = _load_resumed_observations(data)
    assert len(loaded) == 1
    assert data.read_text() == row + '\n'

    data.write_text('{"bad":\n' + row + '\n')
    with pytest.raises(ValueError, match='Corrupt scoreboard observations line'):
        _load_resumed_observations(data)


def test_scan_rejects_unopenable_video(tmp_path, monkeypatch):
    model_dir = tmp_path / 'models'
    model_dir.mkdir()
    (model_dir / 'dummy.onnx').write_bytes(b'onnx')
    cfg = tmp_path / 'cfg.json'
    cfg.write_text(json.dumps({
        'score_sample_interval_s': 1.0,
        'ocr_model_dir': 'models',
        'scoreboard_team_labels': ['CAN', 'SWE'],
        'scoreboard_crop_normalized': [0, 0, 1, 1],
    }))
    monkeypatch.setattr(ScoreboardObserver, '__init__', lambda self, **kw: None)
    missing = tmp_path / 'missing.mp4'
    missing.write_bytes(b'not-a-video')
    with pytest.raises(ValueError, match='Cannot open score source video'):
        scan(missing, cfg, tmp_path / 'out')
