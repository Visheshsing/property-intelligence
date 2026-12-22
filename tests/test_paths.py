from src import paths


def test_make_logger_creates_log_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LOG_DIR", tmp_path / "log")
    lg = paths.make_logger("t_paths", "t.log")
    assert (tmp_path / "log" / "t.log").exists()
    n = len(lg.handlers)
    assert len(paths.make_logger("t_paths", "t.log").handlers) == n
