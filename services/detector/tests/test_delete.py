"""POST /api/delete: a video and everything made from it go to data/trash/, nothing is erased."""
import pytest

from api import runner, server


@pytest.fixture
def root(tmp_path, monkeypatch):
    for mod in (runner, server):
        for name, sub in (("CALIB", "calib"), ("SHOTS", "shots"), ("RUNS", "runs"), ("WORK", "data/work"),
                          ("CACHE", "data/app"), ("VIDEOS", "data/videos"), ("UPLOADS", "data/videos/uploads"),
                          ("PROXIES", "data/proxies")):
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, tmp_path / sub)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(server, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(runner.JOBS, "jobs", {})
    return tmp_path


def touch(p, text="x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_delete_moves_the_video_and_its_results_to_the_trash(root):
    files = [touch(root / "data/videos/uploads/game.mp4"), touch(root / "data/proxies/game.mp4"),
             touch(root / "calib/game.json"), touch(root / "shots/game.json"),
             touch(root / "shots/game_positions.json"), touch(root / "runs/game/20260101-000000/log.txt"),
             touch(root / "data/work/game/input.mp4"), touch(root / "data/app/median/game-17-42.jpg")]
    keep = [touch(root / "data/proxies/game_2.mp4"), touch(root / "shots/game_2.json"),
            touch(root / "data/app/median/game_2-17-42.jpg")]
    r = server.delete_video("game")
    assert "game" not in runner.scan() and "game_2" in runner.scan()
    assert not any(f.exists() for f in files) and all(f.exists() for f in keep)
    trash = root / r["trash"]
    assert trash.parent == root / "data/trash"
    for f in files:
        assert (trash / f.relative_to(root)).read_text() == "x"
    assert len(r["moved"]) == 8


def test_delete_refuses_a_video_being_processed(root):
    touch(root / "data/proxies/game.mp4")
    job = runner.Job("game", full=True)
    job.state = "running"
    runner.JOBS.jobs["game"] = job
    with pytest.raises(server.ApiError) as e:
        server.delete_video("game")
    assert e.value.status == 409 and (root / "data/proxies/game.mp4").exists()


@pytest.mark.parametrize("vid", ["missing", "../calib", ".hidden", ""])
def test_delete_refuses_unknown_or_unsafe_ids(root, vid):
    with pytest.raises(server.ApiError):
        server.delete_video(vid)
