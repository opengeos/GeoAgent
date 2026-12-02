"""
Dependency Manager for OpenGeoAgent

Manages a virtual environment for plugin dependencies
to avoid polluting the QGIS built-in Python environment.

The venv is created at ~/.open_geoagent/venv_pyX.Y and its
site-packages directory is added to sys.path at runtime.

All ``subprocess`` calls in this module use list-form argv built from
internal constants (the resolved Python interpreter, the resolved ``uv``
binary, fixed flags) and never accept user-supplied input or run with
``shell=True``. The ``# nosec`` annotations on the import and call sites
document this explicitly for the plugins.qgis.org Bandit scan.
"""

import importlib
import importlib.metadata
import importlib.util
import os
import platform
import re
import shutil
import subprocess  # nosec B404
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

from qgis.PyQt.QtCore import QThread, pyqtSignal

# Dependency specs: (import_name, pip_install_name)
MIN_PYTHON_VERSION = (3, 11)
CORE_RUNTIME_PACKAGES = [
    ("geoagent", "GeoAgent[providers]>=1.9.1"),
    ("strands", "strands-agents>=1.37"),
    ("pydantic", "pydantic>=2.0"),
]
PROVIDER_PACKAGES = [
    # openai>=2.0 is required by the default openai-codex provider, which uses
    # the Responses API. Older 1.x releases fail at import time.
    ("openai", "openai>=2.0"),
    ("anthropic", "anthropic>=0.40"),
    ("google.genai", "google-genai>=1.0"),
    ("ollama", "ollama>=0.3"),
    ("litellm", "strands-agents[litellm]>=1.37"),
]
# strands-vllm is deliberately absent: it pins openai<2.0, which cannot resolve
# against the openai>=2.0 that GeoAgent[providers] and the default openai-codex
# provider require, so including it here breaks the whole install. Reach a vLLM
# server through the openai-compatible provider and its /v1 URL instead.
WHITEBOX_PACKAGES = [("whitebox", "whitebox>=2.3.6")]
NASA_PACKAGES = [("earthaccess", "earthaccess>=0.10")]
GEE_PACKAGES = [
    ("ee", "earthengine-api>=1.0"),
    ("geemap", "geemap"),
]
STAC_PACKAGES = [
    ("pystac_client", "pystac-client>=0.8"),
    ("planetary_computer", "planetary-computer>=1.0"),
]

DEPENDENCY_GROUPS = {
    "Core Providers": CORE_RUNTIME_PACKAGES + PROVIDER_PACKAGES,
    "WhiteboxTools": CORE_RUNTIME_PACKAGES + WHITEBOX_PACKAGES,
    "NASA Earthdata/OPERA": CORE_RUNTIME_PACKAGES + NASA_PACKAGES,
    "GEE Data Catalogs": CORE_RUNTIME_PACKAGES + GEE_PACKAGES,
    "STAC": CORE_RUNTIME_PACKAGES + STAC_PACKAGES,
    # GeoAI SamGeo runs through the separate GeoAI QGIS plugin runtime. Keep
    # OpenGeoAgent's dependency set lightweight and let the GeoAI plugin manage
    # PyTorch/SamGeo installation in its own venv.
    "GeoAI": CORE_RUNTIME_PACKAGES,
}


def _dedupe_packages(packages: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Return dependency specs with duplicate import names removed."""
    seen = set()
    out = []
    for import_name, pip_name in packages:
        if import_name in seen:
            continue
        seen.add(import_name)
        out.append((import_name, pip_name))
    return out


DEPENDENCY_GROUPS["All"] = _dedupe_packages(
    [
        *CORE_RUNTIME_PACKAGES,
        *PROVIDER_PACKAGES,
        *WHITEBOX_PACKAGES,
        *NASA_PACKAGES,
        *GEE_PACKAGES,
        *STAC_PACKAGES,
    ]
)

# Backwards-compatible name used by tests and settings UI. These are the
# packages needed for the default provider surface, not every optional mode.
REQUIRED_PACKAGES = DEPENDENCY_GROUPS["Core Providers"]

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".open_geoagent")
PYTHON_VERSION = f"py{sys.version_info.major}.{sys.version_info.minor}"


def get_venv_dir() -> str:
    """Get the path to the plugin's virtual environment directory.

    Returns:
        Path to the venv directory (~/.open_geoagent/venv_pyX.Y).
    """
    return os.path.join(CACHE_DIR, f"venv_{PYTHON_VERSION}")


def get_venv_python_path(venv_dir: Optional[str] = None) -> str:
    """Get the path to the Python executable inside the venv.

    Args:
        venv_dir: Path to the venv directory. Defaults to get_venv_dir().

    Returns:
        Path to the venv's Python executable.
    """
    if venv_dir is None:
        venv_dir = get_venv_dir()
    if sys.platform == "win32":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python3")


def get_venv_site_packages(venv_dir: Optional[str] = None) -> str:
    """Get the path to the venv's site-packages directory.

    Args:
        venv_dir: Path to the venv directory. Defaults to get_venv_dir().

    Returns:
        Path to the venv's site-packages directory.
    """
    if venv_dir is None:
        venv_dir = get_venv_dir()
    if sys.platform == "win32":
        return os.path.join(venv_dir, "Lib", "site-packages")

    # On Unix, detect the actual Python version directory
    lib_dir = os.path.join(venv_dir, "lib")
    if os.path.isdir(lib_dir):
        for entry in sorted(os.listdir(lib_dir)):
            if entry.startswith("python"):
                candidate = os.path.join(lib_dir, entry, "site-packages")
                if os.path.isdir(candidate):
                    return candidate

    # Fallback using current Python version
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return os.path.join(venv_dir, "lib", py_ver, "site-packages")


def venv_exists(venv_dir: Optional[str] = None) -> bool:
    """Check if the plugin's virtual environment exists and has a Python executable.

    Args:
        venv_dir: Path to the venv directory. Defaults to get_venv_dir().

    Returns:
        True if the venv directory and Python executable exist.
    """
    if venv_dir is None:
        venv_dir = get_venv_dir()
    python_path = get_venv_python_path(venv_dir)
    return os.path.isdir(venv_dir) and os.path.isfile(python_path)


def venv_python_usable(venv_dir: Optional[str] = None) -> Tuple[bool, str]:
    """Return whether the venv Python starts with the expected stdlib.

    ``venv_exists`` intentionally stays cheap because it is used by settings
    diagnostics and startup path checks. The installer calls this stronger
    validation before reusing an existing venv for pip operations.
    """
    if venv_dir is None:
        venv_dir = get_venv_dir()
    python_path = get_venv_python_path(venv_dir)
    if not os.path.isdir(venv_dir):
        return False, f"Virtual environment does not exist: {venv_dir}"
    if not os.path.isfile(python_path):
        return False, f"Virtual environment Python is missing: {python_path}"
    return _python_executable_usable(python_path)


def ensure_venv_packages_available() -> bool:
    """Add the venv's site-packages to sys.path if the venv exists.

    This is safe to call multiple times (idempotent). If the venv does not
    exist yet, this is a no-op.

    Returns:
        True if site-packages was added or already present, False if venv
        does not exist.
    """
    if not venv_exists():
        return False

    site_packages = get_venv_site_packages()
    if site_packages not in sys.path:
        sys.path.insert(0, site_packages)
    return True


def _dependency_discoverable(import_name: str) -> Tuple[bool, Optional[str]]:
    """Return whether a dependency is discoverable on ``sys.path``.

    The plugin uses this lightweight check while opening the chat dock. Some
    provider modules are expensive to import, so startup should only confirm
    they are installed and leave full imports to the actual chat request.

    Args:
        import_name: Dotted module name to probe.

    Returns:
        Tuple of (discoverable, error_message). ``error_message`` is ``None``
        when discoverable is ``True``.
    """
    try:
        if importlib.util.find_spec(import_name) is None:
            return False, f"No module named {import_name!r}"
    except (ImportError, ModuleNotFoundError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def _distribution_name(pip_name: str) -> str:
    """Return a best-effort distribution name from a pip requirement string."""
    return (
        pip_name.split("[", 1)[0]
        .split(">", 1)[0]
        .split("<", 1)[0]
        .split("=", 1)[0]
        .strip()
    )


def _dependency_version(pip_name: str) -> Optional[str]:
    """Return an installed distribution version without importing the package."""
    try:
        return importlib.metadata.version(_distribution_name(pip_name))
    except importlib.metadata.PackageNotFoundError:
        return None


def python_runtime_supported() -> bool:
    """Return True when the current Python can install/run GeoAgent."""
    return sys.version_info >= MIN_PYTHON_VERSION


def python_runtime_error() -> str:
    """Return a clear unsupported-runtime message for QGIS users."""
    required = ".".join(str(part) for part in MIN_PYTHON_VERSION)
    current = (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    return (
        f"OpenGeoAgent requires Python {required} or newer because GeoAgent "
        f"requires Python >=3.11. This QGIS session is using Python {current}. "
        "Install a newer QGIS build, or use a QGIS Python environment based on "
        f"Python {required}+."
    )


def dependency_group_names() -> List[str]:
    """Return dependency group names in UI order."""
    return list(DEPENDENCY_GROUPS.keys())


def packages_for_group(group_name: str = "Core Providers") -> List[Tuple[str, str]]:
    """Return dependency specs for one named group."""
    return list(DEPENDENCY_GROUPS.get(group_name, REQUIRED_PACKAGES))


def check_dependencies(group_name: str = "Core Providers") -> List[Dict]:
    """Check if required Python packages are discoverable.

    This intentionally avoids importing provider modules so opening the
    settings panel stays responsive.

    Returns:
        List of dicts with keys: name, pip_name, installed, version, error.
        ``error`` is populated when the package is not discoverable.
    """
    ensure_venv_packages_available()
    results = []
    for import_name, pip_name in packages_for_group(group_name):
        info: Dict = {
            "name": import_name,
            "pip_name": pip_name,
            "installed": False,
            "version": None,
            "error": None,
        }
        discoverable, error = _dependency_discoverable(import_name)
        if discoverable:
            info["installed"] = True
            info["version"] = _dependency_version(pip_name) or "installed"
        else:
            info["error"] = error
        results.append(info)
    return results


def all_dependencies_met() -> bool:
    """Return True if core runtime packages are discoverable.

    This is used on the chat-dock opening path, so it must avoid importing
    heavy provider packages or optional workflow stacks. Full imports happen
    later when the user sends a chat request, where provider/mode-specific
    import errors can be reported in the chat panel.

    Returns:
        True if core dependencies are discoverable on ``sys.path``.
    """
    ensure_venv_packages_available()
    return all(
        _dependency_discoverable(import_name)[0]
        for import_name, _ in CORE_RUNTIME_PACKAGES
    )


def get_missing_packages(group_name: str = "Core Providers") -> List[str]:
    """Return pip install names of missing packages.

    Returns:
        List of pip package names that are not currently importable.
    """
    return [
        dep["pip_name"]
        for dep in check_dependencies(group_name)
        if not dep["installed"]
    ]


def _get_clean_env() -> dict:
    """Get a clean copy of the environment for subprocess calls.

    Removes variables that could interfere with venv creation and pip installs.

    Returns:
        A copy of os.environ with problematic variables removed.
    """
    env = os.environ.copy()
    for var in [
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "QGIS_PREFIX_PATH",
        "QGIS_PLUGINPATH",
    ]:
        env.pop(var, None)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _get_subprocess_kwargs() -> dict:
    """Get platform-specific subprocess keyword arguments.

    On Windows, suppresses the console window that would otherwise pop up
    for each subprocess invocation.

    Returns:
        Dict of kwargs to pass to subprocess.run().
    """
    if platform.system() == "Windows":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def _uv_usable() -> bool:
    """Return True when the cached uv binary exists and verifies successfully."""
    try:
        from .uv_manager import uv_exists, verify_uv

        if not uv_exists():
            return False
        success, _message = verify_uv()
        return bool(success)
    except Exception:
        return False


def _python_executable_names() -> List[str]:
    """Return expected Python executable names for the current runtime."""
    versioned = f"python{sys.version_info.major}.{sys.version_info.minor}"
    names = [versioned, f"python{sys.version_info.major}", "python3", "python"]
    if sys.platform == "win32":
        return [f"{name}.exe" for name in names]
    return names


def _python_version_spec() -> str:
    """Return the Python major.minor version required by this QGIS session."""
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _looks_like_python_executable(path: Optional[str]) -> bool:
    """Return True when *path* names a Python interpreter binary."""
    if not path:
        return False
    name = os.path.basename(path).lower()
    if sys.platform == "win32" and name.endswith(".exe"):
        name = name[:-4]
    return bool(re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", name))


def _add_existing_python_candidate(
    candidates: List[str], seen: set, path: Optional[str]
) -> None:
    """Append *path* when it exists and looks like a Python interpreter."""
    if not path or not _looks_like_python_executable(path):
        return
    normalized = os.path.abspath(path)
    if normalized in seen or not os.path.isfile(normalized):
        return
    candidates.append(normalized)
    seen.add(normalized)


def _is_macos_qgis_app_bundle_python(path: str) -> bool:
    """Return True for Python binaries inside a QGIS macOS .app bundle."""
    if not (platform.system() == "Darwin" or sys.platform == "darwin"):
        return False
    parts = os.path.abspath(path).split(os.sep)
    for idx, part in enumerate(parts):
        lower = part.lower()
        if not (lower.startswith("qgis") and lower.endswith(".app")):
            continue
        return idx + 1 < len(parts) and parts[idx + 1] == "Contents"
    return False


def _python_executable_usable(path: str) -> Tuple[bool, str]:
    """Return whether *path* can run as the current QGIS Python version.

    Some official macOS QGIS app bundles include a ``python3.x`` binary whose
    embedded prefix still points at the QGIS build machine. The file exists and
    looks correct, but a subprocess fails before startup with ``No module named
    encodings``. Validate candidates before using them for ``venv`` or ``uv``.
    """
    code = (
        "import encodings, sys; "
        f"raise SystemExit(0 if sys.version_info[:2] == "
        f"({sys.version_info.major}, {sys.version_info.minor}) else 3)"
    )
    try:
        result = subprocess.run(  # nosec B603
            [path, "-c", code],
            capture_output=True,
            text=True,
            timeout=10,
            env=_get_clean_env(),
            **_get_subprocess_kwargs(),
        )
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

    if result.returncode == 0:
        if _is_macos_qgis_app_bundle_python(path):
            return (
                False,
                "QGIS app-bundle Python is not safe for creating virtual "
                "environments; use uv-managed Python instead.",
            )
        return True, ""
    if result.returncode == 3:
        return False, f"wrong Python version; need {_python_version_spec()}"

    error = (result.stderr or result.stdout or f"exit code {result.returncode}").strip()
    if len(error) > 500:
        error = "..." + error[-500:]
    return False, error


def _first_usable_python_candidate(
    candidates: List[str], rejected: List[str]
) -> Optional[str]:
    """Return the first candidate that starts successfully."""
    for candidate in candidates:
        usable, reason = _python_executable_usable(candidate)
        if usable:
            return candidate
        rejected.append(f"{candidate}: {reason}")
    return None


def _macos_bundle_dirs(path: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(Contents/MacOS, Contents)`` dirs for paths inside a macOS app."""
    if not path:
        return None, None
    normalized = os.path.abspath(path)
    marker = os.path.join("Contents", "MacOS")
    parts = normalized.split(os.sep)
    for idx in range(len(parts) - 1):
        if parts[idx] == "Contents" and parts[idx + 1] == "MacOS":
            macos_dir = os.sep.join(parts[: idx + 2])
            if normalized.startswith(os.sep):
                macos_dir = os.sep + macos_dir.lstrip(os.sep)
            contents_dir = os.path.dirname(macos_dir)
            return macos_dir, contents_dir
    if normalized.endswith(marker):
        return normalized, os.path.dirname(normalized)
    return None, None


def _add_macos_python_candidates(candidates: List[str], seen: set) -> None:
    """Add Python candidates from common QGIS.app bundle layouts."""
    roots = [
        getattr(sys, "_base_executable", None),
        sys.executable,
        getattr(sys, "_base_prefix", None),
        sys.prefix,
    ]
    names = _python_executable_names()

    for root in roots:
        macos_dir, contents_dir = _macos_bundle_dirs(root)
        if not macos_dir or not contents_dir:
            continue

        for name in names:
            _add_existing_python_candidate(
                candidates, seen, os.path.join(macos_dir, name)
            )
            _add_existing_python_candidate(
                candidates, seen, os.path.join(macos_dir, "bin", name)
            )

        framework_versions = [
            f"{sys.version_info.major}.{sys.version_info.minor}",
            "Current",
        ]
        for version in framework_versions:
            framework_bin = os.path.join(
                contents_dir,
                "Frameworks",
                "Python.framework",
                "Versions",
                version,
                "bin",
            )
            for name in names:
                _add_existing_python_candidate(
                    candidates, seen, os.path.join(framework_bin, name)
                )

        _add_existing_python_candidate(
            candidates,
            seen,
            os.path.join(
                contents_dir,
                "Resources",
                "Python.app",
                "Contents",
                "MacOS",
                "Python",
            ),
        )


def _find_python_executable() -> str:
    """Find a working Python executable for subprocess calls.

    In QGIS, ``sys.executable`` can point to the QGIS application binary
    instead of a Python interpreter. On macOS this is commonly
    ``.../QGIS.app/Contents/MacOS/QGIS``; using it with ``uv`` or
    ``python -m venv`` launches a second QGIS instance and causes flags such as
    ``-I`` and ``-c`` to be treated as data sources. This function searches for
    the actual Python executable using multiple platform-specific strategies.

    Returns:
        Path to a Python executable.

    Raises:
        RuntimeError: If no Python interpreter can be found.
    """
    candidates: List[str] = []
    seen = set()
    rejected: List[str] = []

    # Strategy 1: Python may expose the real interpreter separately from the
    # GUI application executable.
    _add_existing_python_candidate(
        candidates, seen, getattr(sys, "_base_executable", None)
    )
    _add_existing_python_candidate(candidates, seen, sys.executable)
    python_exe = _first_usable_python_candidate(candidates, rejected)
    if python_exe:
        return python_exe

    if platform.system() == "Darwin" or sys.platform == "darwin":
        start = len(candidates)
        _add_macos_python_candidates(candidates, seen)
        python_exe = _first_usable_python_candidate(candidates[start:], rejected)
        if python_exe:
            return python_exe

    start = len(candidates)
    windows = platform.system() == "Windows" or sys.platform == "win32"
    prefix_candidates = (
        getattr(sys, "base_prefix", None),
        getattr(sys, "base_exec_prefix", None),
        getattr(sys, "_base_prefix", None),
        sys.prefix,
    )
    for prefix in prefix_candidates:
        if not prefix:
            continue
        for name in _python_executable_names():
            _add_existing_python_candidate(
                candidates, seen, os.path.join(prefix, "bin", name)
            )
            _add_existing_python_candidate(candidates, seen, os.path.join(prefix, name))

    exe_dir = os.path.dirname(sys.executable)
    for name in _python_executable_names():
        _add_existing_python_candidate(candidates, seen, os.path.join(exe_dir, name))

    if windows:
        # QGIS and OSGeo4W layouts keep the real interpreter in
        # ``<root>/apps/Python3x/python.exe`` next to ``<root>/bin``. The copy
        # in ``bin`` relies on PYTHONHOME from the QGIS launcher, so it cannot
        # start on its own (issue #149).
        for path in _windows_apps_python_candidates(exe_dir):
            _add_existing_python_candidate(candidates, seen, path)

    for name in _python_executable_names():
        _add_existing_python_candidate(candidates, seen, shutil.which(name))
    python_exe = _first_usable_python_candidate(candidates[start:], rejected)
    if python_exe:
        return python_exe

    details = "\n".join(f"  {item}" for item in rejected[:8])
    if len(rejected) > 8:
        details += f"\n  ... {len(rejected) - 8} more rejected candidates"

    raise RuntimeError(
        "Could not find a Python interpreter for dependency installation.\n"
        f"sys.executable is not a usable Python interpreter: {sys.executable}\n"
        "OpenGeoAgent cannot safely run QGIS itself as a Python executable."
        + (f"\nRejected Python candidates:\n{details}" if details else "")
    )


def _windows_apps_python_candidates(exe_dir: str) -> List[str]:
    """Return ``apps/Python3x/python.exe`` paths near a Windows QGIS binary.

    Args:
        exe_dir: Directory holding ``sys.executable``, usually ``<root>/bin``.

    Returns:
        Existing interpreter paths, the current Python version first and then
        newer versions before older ones.
    """
    apps_dir = os.path.join(os.path.dirname(exe_dir), "apps")
    if not os.path.isdir(apps_dir):
        return []
    current = sys.version_info.major * 100 + sys.version_info.minor
    found: List[Tuple[int, str]] = []
    for entry in os.listdir(apps_dir):
        match = re.fullmatch(r"python(\d)(\d+)", entry.lower())
        if not match:
            continue
        candidate = os.path.join(apps_dir, entry, "python.exe")
        if os.path.isfile(candidate):
            found.append((int(match.group(1)) * 100 + int(match.group(2)), candidate))
    found.sort(key=lambda item: (item[0] != current, -item[0]))
    return [path for _version, path in found]


def _create_venv_with_env_builder(venv_dir: str) -> bool:
    """Attempt to create a virtual environment using venv.EnvBuilder (in-process).

    .. warning::
        ``EnvBuilder`` internally uses ``sys.executable`` to copy the Python
        binary into the venv.  On QGIS Windows ``sys.executable`` is
        ``qgis-bin.exe`` and on macOS it may be the ``QGIS`` app binary, so
        this would copy QGIS itself and later subprocess calls would launch a
        new QGIS instance. Therefore this function is **skipped** when
        ``sys.executable`` does not look like a Python interpreter.

    Args:
        venv_dir: Path where the venv should be created.

    Returns:
        True if the venv was created and the Python executable exists.
    """
    # Guard: only safe when sys.executable is actually Python.
    if not _looks_like_python_executable(sys.executable):
        return False

    try:
        import venv as venv_mod

        builder = venv_mod.EnvBuilder(with_pip=True)
        builder.create(venv_dir)
        return os.path.isfile(get_venv_python_path(venv_dir))
    except Exception:
        return False


def _try_copy_python_executable(venv_dir: str) -> bool:
    """Copy the current Python executable into the venv as a recovery step.

    This handles the case where venv creation produced the directory structure
    but did not place the Python executable (known to happen with QGIS's
    embedded Python on Windows).

    Args:
        venv_dir: Path to the venv directory.

    Returns:
        True if the Python executable now exists at the expected path.
    """
    python_path = get_venv_python_path(venv_dir)
    if os.path.isfile(python_path):
        return True

    target_dir = os.path.dirname(python_path)
    os.makedirs(target_dir, exist_ok=True)

    try:
        shutil.copy2(_find_python_executable(), python_path)
        return os.path.isfile(python_path)
    except (OSError, shutil.SameFileError):
        return False


def _cleanup_partial_venv(venv_dir: str) -> None:
    """Remove a partially created venv directory (best-effort).

    Args:
        venv_dir: Path to the venv directory to clean up.
    """
    if os.path.isdir(venv_dir):
        try:
            shutil.rmtree(venv_dir)
        except OSError:
            pass


def _verify_pip_and_return(python_path: str) -> str:
    """Ensure pip is available in the venv and return the python path.

    Args:
        python_path: Path to the venv's Python executable.

    Returns:
        The *python_path* if pip is verified.

    Raises:
        RuntimeError: If pip cannot be made available.
    """
    usable, reason = _python_executable_usable(python_path)
    if not usable:
        raise RuntimeError(
            "Virtual environment Python is not usable.\n"
            f"Python path: {python_path}\n"
            f"Error: {reason}"
        )

    env = _get_clean_env()
    kwargs = _get_subprocess_kwargs()

    # Try ensurepip (may already be present from EnvBuilder)
    subprocess.run(  # nosec B603
        [python_path, "-m", "ensurepip", "--upgrade"],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        **kwargs,
    )

    # Verify pip works
    result = subprocess.run(  # nosec B603
        [python_path, "-m", "pip", "--version"],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        **kwargs,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "pip is not available in the virtual environment.\n"
            f"Python path: {python_path}\n"
            f"Error: {result.stderr or result.stdout}"
        )

    return python_path


def _truncated_subprocess_output(result) -> str:
    """Return compact stderr/stdout text from a subprocess result."""
    output = result.stderr or result.stdout or "Unknown error"
    if len(output) > 1500:
        output = output[:500] + "\n...\n" + output[-1000:]
    return output


def _ensure_usable_venv(
    venv_dir: str,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> str:
    """Return a usable venv Python, recreating stale broken venvs when needed."""
    if venv_exists(venv_dir):
        usable, reason = venv_python_usable(venv_dir)
        if usable:
            return get_venv_python_path(venv_dir)
        if progress_callback:
            progress_callback(
                5,
                "Existing virtual environment is unusable; recreating it...",
            )
        _cleanup_partial_venv(venv_dir)

    if progress_callback:
        progress_callback(5, "Creating virtual environment...")
    return create_venv(venv_dir)


def create_venv(venv_dir: str) -> str:
    """Create a virtual environment at the specified path.

    When uv is available, uses ``uv venv`` which is faster and does not
    require pip to be bootstrapped inside the venv. uv first tries the QGIS
    Python interpreter and then falls back to a uv-managed Python of the same
    version, which covers QGIS builds whose bundled interpreter cannot start
    outside QGIS.

    Otherwise uses a multi-strategy approach to handle embedded Python
    environments where ``sys.executable`` may point to the QGIS application
    binary rather than a Python interpreter.

    Pip fallback strategy order:
        1. Subprocess using the real Python executable found by
           ``_find_python_executable()`` (primary for QGIS app bundles).
        2. In-process ``venv.EnvBuilder`` (fallback, only when
           ``sys.executable`` is already a Python interpreter).
        3. Recovery: copy the real Python executable into the venv when the
           directory was created but the executable is missing.

    Args:
        venv_dir: Path where the venv should be created.

    Returns:
        Path to the Python executable inside the newly created venv.

    Raises:
        RuntimeError: If venv creation fails after all strategies.
    """
    from .uv_manager import get_uv_path

    if not python_runtime_supported():
        raise RuntimeError(python_runtime_error())

    os.makedirs(os.path.dirname(venv_dir), exist_ok=True)

    python_path = get_venv_python_path(venv_dir)
    env = _get_clean_env()
    kwargs = _get_subprocess_kwargs()

    python_exe: Optional[str] = None
    python_lookup_error = ""
    try:
        python_exe = _find_python_executable()
    except RuntimeError as exc:
        python_lookup_error = str(exc)

    uv_error = ""

    # Strategy 0: Use uv venv when available (fastest, no pip needed). If the
    # official macOS QGIS bundle exposes only an unstartable python3.x binary,
    # require uv-managed Python for the matching version instead of letting uv
    # reuse the broken app-bundle interpreter.
    if _uv_usable():
        uv_path = get_uv_path()
        # Try the QGIS interpreter first so the venv matches it exactly. If it
        # is missing or uv cannot use it (for example an OSGeo4W python3.exe
        # that only starts with the launcher's PYTHONHOME, issue #149), let uv
        # provide a managed Python of the same version instead.
        # The managed attempt may download a Python, so it gets more time.
        attempts = []
        if python_exe is not None:
            attempts.append((["--python", python_exe], 120))
        attempts.append((["--managed-python", "--python", _python_version_spec()], 600))
        uv_errors = []
        for attempt, timeout in attempts:
            try:
                result = subprocess.run(  # nosec B603
                    [uv_path, "venv", *attempt, venv_dir],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    env=env,
                    **kwargs,
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                uv_errors.append(f"{type(exc).__name__}: {exc}")
                _cleanup_partial_venv(venv_dir)
                continue
            if result.returncode == 0 and os.path.isfile(python_path):
                usable, reason = _python_executable_usable(python_path)
                if usable:
                    return python_path
                uv_errors.append(
                    "uv created a virtual environment, but its Python could "
                    f"not start: {reason}"
                )
            elif result.returncode != 0:
                uv_errors.append(
                    (result.stderr or result.stdout or "").strip()
                    or f"exit code {result.returncode}"
                )
            # Clean up before the next attempt or the pip strategies.
            _cleanup_partial_venv(venv_dir)
        uv_error = "\n".join(uv_errors)

    # Strategy 1: Subprocess with the real Python executable
    subprocess_error = ""
    if python_exe is None:
        raise RuntimeError(
            "Could not create a virtual environment because no working Python "
            "interpreter was found. uv was either unavailable or could not "
            f"create one from the {_python_version_spec()} version request.\n\n"
            + (f"uv error: {uv_error}\n\n" if uv_error else "")
            + python_lookup_error
        )

    cmd = [python_exe, "-m", "venv", venv_dir]
    result = subprocess.run(  # nosec B603
        cmd,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        **kwargs,
    )

    if result.returncode == 0 and os.path.isfile(python_path):
        return _verify_pip_and_return(python_path)

    if result.returncode != 0:
        subprocess_error = result.stderr or result.stdout or ""

    # Clean up partial venv before retrying
    _cleanup_partial_venv(venv_dir)

    # Strategy 2: In-process EnvBuilder (skipped when sys.executable is not Python)
    if _create_venv_with_env_builder(venv_dir):
        return _verify_pip_and_return(python_path)

    _cleanup_partial_venv(venv_dir)

    # Strategy 3: Create venv without pip, then copy Python executable if needed
    strategy3_error = ""
    try:
        result2 = subprocess.run(  # nosec B603
            [python_exe, "-m", "venv", "--without-pip", venv_dir],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            **kwargs,
        )
        if result2.returncode == 0:
            if not os.path.isfile(python_path):
                _try_copy_python_executable(venv_dir)
            if os.path.isfile(python_path):
                return _verify_pip_and_return(python_path)
        else:
            strategy3_error = result2.stderr or result2.stdout or ""
    except Exception as exc:
        strategy3_error = f"{type(exc).__name__}: {exc}"

    # All strategies failed
    details = [
        f"sys.executable: {sys.executable}",
        f"Python found: {python_exe}",
        f"Target venv: {venv_dir}",
        f"Expected python: {python_path}",
        f"Platform: {sys.platform}",
    ]
    if subprocess_error:
        details.append(f"Subprocess error: {subprocess_error}")
    if uv_error:
        details.append(f"uv error: {uv_error}")
    if strategy3_error:
        details.append(f"Strategy 3 error: {strategy3_error}")

    raise RuntimeError(
        "Failed to create virtual environment after trying multiple strategies.\n\n"
        "This can happen when QGIS bundles Python in a way that prevents\n"
        "standard venv creation.\n\n"
        "You can try installing manually with:\n"
        '  pip install "GeoAgent[providers]>=1.9.1"\n\n'
        "Details:\n" + "\n".join(f"  {d}" for d in details)
    )


def install_packages(
    venv_dir: str,
    packages: List[str],
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Tuple[bool, str]:
    """Install packages into the virtual environment.

    Uses uv when available for significantly faster installation,
    falling back to pip otherwise.

    Args:
        venv_dir: Path to the venv directory.
        packages: List of pip package names to install.
        progress_callback: Optional callback for progress updates (percent, message).

    Returns:
        Tuple of (success, message).
    """
    from .uv_manager import get_uv_path

    python_path = get_venv_python_path(venv_dir)
    env = _get_clean_env()
    kwargs = _get_subprocess_kwargs()

    usable, reason = venv_python_usable(venv_dir)
    if not usable:
        return (
            False,
            "Virtual environment Python is not usable. Re-run dependency "
            f"installation to recreate it.\nPython path: {python_path}\n"
            f"Error: {reason}",
        )

    use_uv = _uv_usable()
    pip_cmd = [
        python_path,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--disable-pip-version-check",
        "--prefer-binary",
    ] + packages
    if use_uv:
        uv_path = get_uv_path()
        cmd = [
            uv_path,
            "pip",
            "install",
            "--python",
            python_path,
            "--upgrade",
        ] + packages
    else:
        cmd = pip_cmd

    if progress_callback:
        installer = "uv" if use_uv else "pip"
        progress_callback(20, f"Installing ({installer}): {', '.join(packages)}...")

    result = subprocess.run(  # nosec B603
        cmd,
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        **kwargs,
    )

    if result.returncode == 0:
        return True, "Packages installed successfully."

    error_output = _truncated_subprocess_output(result)

    if use_uv:
        if progress_callback:
            progress_callback(45, "uv install failed, retrying with pip...")
        try:
            _verify_pip_and_return(python_path)
        except RuntimeError as exc:
            return (
                False,
                "uv pip install failed and pip fallback is unavailable.\n\n"
                f"uv error:\n{error_output}\n\npip bootstrap error:\n{exc}",
            )

        pip_result = subprocess.run(  # nosec B603
            pip_cmd,
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
            **kwargs,
        )
        if pip_result.returncode == 0:
            return True, "Packages installed successfully."
        return (
            False,
            "uv pip install failed, and pip fallback also failed.\n\n"
            f"uv error:\n{error_output}\n\n"
            f"pip error:\n{_truncated_subprocess_output(pip_result)}",
        )

    return False, f"pip install failed:\n{error_output}"


class DepsInstallWorker(QThread):
    """Worker thread for creating a venv and installing dependencies."""

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(bool, str)

    def __init__(self, group_name: str = "Core Providers", parent=None):
        super().__init__(parent)
        self.group_name = group_name or "Core Providers"

    def run(self):
        """Execute uv download, venv creation, and dependency installation."""
        try:
            from .uv_manager import download_uv

            if not python_runtime_supported():
                self.finished.emit(False, python_runtime_error())
                return

            start_time = time.time()
            venv_dir = get_venv_dir()

            # Step 0: Download uv if needed (fast package installer)
            if not _uv_usable():
                self.progress.emit(2, "Downloading uv package installer...")
                success, msg = download_uv(
                    progress_callback=lambda p, m: self.progress.emit(
                        2 + int(p * 0.03), m
                    ),
                )
                if not success:
                    # Non-fatal: fall back to pip
                    self.progress.emit(5, "uv unavailable, using pip instead.")
                else:
                    self.progress.emit(5, "uv ready.")

            # Step 1: Create venv if needed, or recreate stale broken venvs
            try:
                _ensure_usable_venv(
                    venv_dir,
                    progress_callback=lambda p, m: self.progress.emit(p, m),
                )
            except RuntimeError as e:
                self.finished.emit(False, str(e))
                return
            self.progress.emit(10, "Virtual environment ready.")

            # Step 2: Verify pip (only needed when not using uv)
            use_uv = _uv_usable()
            if not use_uv:
                self.progress.emit(12, "Verifying pip...")
                python_path = get_venv_python_path(venv_dir)
                env = _get_clean_env()
                kwargs = _get_subprocess_kwargs()

                result = subprocess.run(  # nosec B603
                    [python_path, "-m", "pip", "--version"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    env=env,
                    **kwargs,
                )
                if result.returncode != 0:
                    self.finished.emit(
                        False,
                        "pip is not available in the virtual environment.\n"
                        "Please install dependencies manually:\n"
                        'pip install "GeoAgent[providers]>=1.9.1"',
                    )
                    return
            self.progress.emit(15, "Package installer ready.")

            # Step 3: Install missing packages
            missing = get_missing_packages(self.group_name)
            if not missing:
                self.finished.emit(
                    True,
                    f"All {self.group_name} dependencies are already installed.",
                )
                return

            self.progress.emit(20, f"Installing: {', '.join(missing)}...")
            success, message = install_packages(
                venv_dir,
                missing,
                progress_callback=lambda p, m: self.progress.emit(
                    20 + int(p * 0.65), m
                ),
            )
            if not success:
                self.finished.emit(False, message)
                return
            self.progress.emit(85, "Packages installed.")

            # Step 4: Add venv to sys.path
            self.progress.emit(90, "Configuring package paths...")
            ensure_venv_packages_available()

            # Step 5: Verify imports
            self.progress.emit(95, "Verifying installations...")
            still_missing = get_missing_packages(self.group_name)

            elapsed = time.time() - start_time
            if elapsed >= 60:
                minutes, seconds = divmod(int(round(elapsed)), 60)
                elapsed_str = f"{minutes}:{seconds:02d}"
            else:
                elapsed_str = f"{elapsed:.1f}s"

            if still_missing:
                self.finished.emit(
                    False,
                    f"The following packages could not be verified: "
                    f"{', '.join(still_missing)}.\n"
                    "You may need to restart QGIS for changes to take effect.",
                )
            else:
                self.progress.emit(100, f"All dependencies installed in {elapsed_str}!")
                self.finished.emit(
                    True,
                    f"All {self.group_name} dependencies installed in {elapsed_str}!",
                )

        except subprocess.TimeoutExpired:
            self.finished.emit(False, "Installation timed out after 10 minutes.")
        except Exception as e:
            self.finished.emit(False, f"Unexpected error: {str(e)}")
