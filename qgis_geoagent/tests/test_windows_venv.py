"""Tests for venv creation with Windows QGIS/OSGeo4W Python layouts (issue #149)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest


def _osgeo4w_layout(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a fake OSGeo4W tree with a launcher python3.exe and apps Python.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        ``(root, bin_python, apps_python)`` paths.
    """
    root = tmp_path / "OSGeo4W"
    (root / "bin").mkdir(parents=True)
    version = f"{sys.version_info.major}{sys.version_info.minor}"
    apps_python = root / "apps" / f"Python{version}" / "python.exe"
    apps_python.parent.mkdir(parents=True)
    older_python = root / "apps" / "Python39" / "python.exe"
    older_python.parent.mkdir(parents=True)
    bin_python = root / "bin" / "python3.exe"
    for path in (bin_python, apps_python, older_python):
        path.write_text("", encoding="utf-8")
    return root, bin_python, apps_python


def _use_windows(monkeypatch: pytest.MonkeyPatch, deps_manager, executable: Path):
    """Make ``deps_manager`` behave as if QGIS runs ``executable`` on Windows.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        deps_manager: The imported ``open_geoagent.deps_manager`` module.
        executable: Path to report as ``sys.executable``.
    """
    documents = executable.parents[2] / "Documents"
    monkeypatch.setattr(deps_manager.platform, "system", lambda: "Windows")
    monkeypatch.setattr(deps_manager.sys, "platform", "win32")
    monkeypatch.setattr(deps_manager.sys, "executable", str(executable))
    monkeypatch.setattr(
        deps_manager.sys, "_base_executable", str(executable), raising=False
    )
    for name in ("_base_prefix", "base_prefix", "base_exec_prefix", "prefix"):
        monkeypatch.setattr(deps_manager.sys, name, str(documents), raising=False)
    monkeypatch.setattr(deps_manager.shutil, "which", lambda _name: None)


def test_windows_skips_unstartable_osgeo4w_bin_python(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A python3.exe that cannot find its stdlib must not be used for the venv."""
    from open_geoagent import deps_manager

    _root, bin_python, apps_python = _osgeo4w_layout(tmp_path)
    _use_windows(monkeypatch, deps_manager, bin_python)
    checked = []

    def fake_usable(path):
        checked.append(path)
        if path == str(bin_python):
            return False, "ModuleNotFoundError: No module named 'encodings'"
        return path == str(apps_python), ""

    monkeypatch.setattr(deps_manager, "_python_executable_usable", fake_usable)

    assert deps_manager._find_python_executable() == str(apps_python)
    assert checked[0] == str(bin_python)


def test_windows_raises_when_no_candidate_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without a working interpreter the lookup fails instead of guessing."""
    from open_geoagent import deps_manager

    _root, bin_python, _apps_python = _osgeo4w_layout(tmp_path)
    _use_windows(monkeypatch, deps_manager, bin_python)
    monkeypatch.setattr(
        deps_manager,
        "_python_executable_usable",
        lambda _path: (False, "No module named 'encodings'"),
    )

    with pytest.raises(RuntimeError, match="Rejected Python candidates"):
        deps_manager._find_python_executable()


def test_create_venv_falls_back_to_uv_managed_python(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When uv cannot use the QGIS interpreter it retries with managed Python."""
    from open_geoagent import deps_manager
    import open_geoagent.uv_manager as uv_manager

    venv_dir = str(tmp_path / "venv")
    expected_python = Path(deps_manager.get_venv_python_path(venv_dir))
    commands = []

    def fake_run(cmd, **_kwargs):
        if cmd[:2] != ["/tmp/uv", "venv"]:
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        commands.append(cmd)
        if "--managed-python" not in cmd:
            return types.SimpleNamespace(
                returncode=2,
                stdout="",
                stderr="Failed to inspect Python interpreter from provided path",
            )
        expected_python.parent.mkdir(parents=True, exist_ok=True)
        expected_python.write_text("", encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(deps_manager, "python_runtime_supported", lambda: True)
    monkeypatch.setattr(deps_manager, "_uv_usable", lambda: True)
    monkeypatch.setattr(uv_manager, "get_uv_path", lambda: "/tmp/uv")
    monkeypatch.setattr(
        deps_manager, "_find_python_executable", lambda: "C:/QGIS/python.exe"
    )
    monkeypatch.setattr(deps_manager.subprocess, "run", fake_run)

    assert deps_manager.create_venv(venv_dir) == str(expected_python)
    assert commands == [
        ["/tmp/uv", "venv", "--python", "C:/QGIS/python.exe", venv_dir],
        [
            "/tmp/uv",
            "venv",
            "--managed-python",
            "--python",
            deps_manager._python_version_spec(),
            venv_dir,
        ],
    ]


def test_create_venv_falls_back_after_uv_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A timed-out uv attempt must not abort the fallback chain."""
    import subprocess

    from open_geoagent import deps_manager
    import open_geoagent.uv_manager as uv_manager

    venv_dir = str(tmp_path / "venv")
    expected_python = Path(deps_manager.get_venv_python_path(venv_dir))
    timeouts = []

    def fake_run(cmd, timeout=None, **_kwargs):
        if cmd[:2] != ["/tmp/uv", "venv"]:
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        timeouts.append(timeout)
        if "--managed-python" not in cmd:
            Path(venv_dir).mkdir(parents=True, exist_ok=True)
            raise subprocess.TimeoutExpired(cmd, timeout)
        assert not Path(venv_dir).exists(), "partial venv was not cleaned up"
        expected_python.parent.mkdir(parents=True, exist_ok=True)
        expected_python.write_text("", encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(deps_manager, "python_runtime_supported", lambda: True)
    monkeypatch.setattr(deps_manager, "_uv_usable", lambda: True)
    monkeypatch.setattr(uv_manager, "get_uv_path", lambda: "/tmp/uv")
    monkeypatch.setattr(
        deps_manager, "_find_python_executable", lambda: "C:/QGIS/python.exe"
    )
    monkeypatch.setattr(deps_manager.subprocess, "run", fake_run)

    assert deps_manager.create_venv(venv_dir) == str(expected_python)
    assert timeouts == [120, 600]
