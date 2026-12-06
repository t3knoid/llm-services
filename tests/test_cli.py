import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from llmctl.cli import main

REPO = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
VALID = FIXTURES / "valid" / "nvidia-test-card-8gb__test-chat-q4.yaml"


def test_validate_valid_file_exits_zero(capsys):
    assert main(["validate", str(VALID)]) == 0
    assert f"{VALID}: ok" in capsys.readouterr().out


def test_validate_broken_file_exits_nonzero_and_names_field(capsys):
    broken = next((FIXTURES / "invalid" / "cuda13-on-pascal").glob("*.yaml"))
    assert main(["validate", str(VALID), str(broken)]) == 1
    out = capsys.readouterr().out
    assert f"{broken}: error: backend:" in out
    assert "2 profile(s) checked, 1 failed" in out


def test_validate_defaults_to_profiles_dir(tmp_path, monkeypatch, capsys):
    (tmp_path / "profiles").mkdir()
    shutil.copy(VALID, tmp_path / "profiles" / VALID.name)
    monkeypatch.chdir(tmp_path)
    assert main(["validate"]) == 0
    assert "1 profile(s) checked, 0 failed" in capsys.readouterr().out


def test_validate_with_no_profiles_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["validate"]) == 1


def test_strict_turns_warnings_into_errors(tmp_path, capsys):
    path = tmp_path / VALID.name
    path.write_text(VALID.read_text().replace("a" * 64, "<fill in>"))
    assert main(["validate", str(path)]) == 0
    assert "warning: chat.sha256" in capsys.readouterr().out
    assert main(["validate", "--strict", str(path)]) == 1
    assert "error: chat.sha256" in capsys.readouterr().out


def test_planned_commands_are_listed_and_exit_2(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    help_text = capsys.readouterr().out
    for command in ("list", "detect", "validate", "use", "download", "show"):
        assert command in help_text
    assert main(["download", "anything"]) == 2


def test_schema_prints_json(capsys):
    assert main(["schema"]) == 0
    assert '"title": "llm-services GPU profile (schema v1)"' in capsys.readouterr().out


def test_module_entry_point_validates_repo_profiles():
    """The M1 'Done when' check: `llmctl validate profiles/*.yaml` exits 0."""
    profiles = sorted(str(p.relative_to(REPO)) for p in (REPO / "profiles").glob("*.yaml"))
    proc = subprocess.run(
        [sys.executable, "-m", "llmctl", "validate", *profiles],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
