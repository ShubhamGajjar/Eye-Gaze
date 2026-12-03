"""`uv run eyegaze` with no command opens the app; a command runs only that command."""

from typer.testing import CliRunner

from eyegaze.cli import app
from eyegaze.collect import server


def test_no_command_starts_the_app_and_commands_do_not(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(server, "serve", lambda paths, **kw: calls.append((paths.data, kw)))
    runner = CliRunner()

    assert runner.invoke(app, []).exit_code == 0
    assert calls[-1][1] == {"host": "127.0.0.1", "port": 8765, "open_browser": True}

    result = runner.invoke(app, ["--port", "8799", "--no-open", "--data-dir", str(tmp_path)])
    assert result.exit_code == 0
    assert calls[-1] == (tmp_path, {"host": "127.0.0.1", "port": 8799, "open_browser": False})

    assert runner.invoke(app, ["protocols"]).exit_code == 0
    assert len(calls) == 2  # a command never starts the server
    assert runner.invoke(app, ["collect"]).exit_code != 0  # the old command is gone
