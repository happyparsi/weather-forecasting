#!/usr/bin/env python3
"""
Weather Forecasting System — Virtual Environment Creator.

Creates a Python virtual environment, installs all dependencies,
verifies the installation, and prints a summary report.

Usage
-----
    python scripts/create_venv.py [--venv-name weather_env] [--python python3.11]
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Reconfigure standard streams to UTF-8 on Windows to prevent UnicodeEncodeErrors
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = ROOT / "requirements.txt"

# ── Critical packages to verify after install ─────────────────────────────────
VERIFY_PACKAGES: List[Tuple[str, str]] = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scikit-learn", "sklearn"),
    ("xgboost", "xgboost"),
    ("lightgbm", "lightgbm"),
    ("catboost", "catboost"),
    ("torch", "torch"),
    ("statsmodels", "statsmodels"),
    ("prophet", "prophet"),
    ("optuna", "optuna"),
    ("mlflow", "mlflow"),
    ("shap", "shap"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("plotly", "plotly"),
    ("meteostat", "meteostat"),
    ("rich", "rich"),
    ("jinja2", "jinja2"),
]


def _run(cmd: List[str], capture: bool = False) -> subprocess.CompletedProcess:
    """Run a subprocess command with optional output capture."""
    kwargs: Dict = {"check": True}
    if capture:
        kwargs["capture_output"] = True
        kwargs["text"] = True
    return subprocess.run(cmd, **kwargs)  # noqa: S603


def _pip(venv_pip: Path, args: List[str]) -> None:
    _run([str(venv_pip)] + args)


def _python_version(python_exe: str) -> str:
    result = subprocess.run(
        [python_exe, "--version"], capture_output=True, text=True, check=True
    )
    return result.stdout.strip() or result.stderr.strip()


def _section(title: str) -> None:
    width = 70
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def create_venv(venv_name: str = "weather_env", python_exe: str = "python") -> Path:
    """Create the virtual environment."""
    _section("Step 1 — Creating Virtual Environment")
    venv_path = ROOT / venv_name

    if venv_path.exists():
        print(f"  ⚠  Virtual environment already exists at: {venv_path}")
        overwrite = input("  Overwrite? [y/N]: ").strip().lower()
        if overwrite == "y":
            import shutil
            shutil.rmtree(venv_path)
            print(f"  ✓ Removed existing venv at {venv_path}")
        else:
            print("  → Using existing venv.")
            return venv_path

    print(f"  Python: {_python_version(python_exe)}")
    print(f"  Path  : {venv_path}")

    _run([python_exe, "-m", "venv", str(venv_path)])
    print(f"  ✓ Virtual environment created at: {venv_path}")
    return venv_path


def get_venv_executables(venv_path: Path) -> Tuple[Path, Path]:
    """Return (python_exe, pip_exe) inside the venv."""
    if platform.system() == "Windows":
        python = venv_path / "Scripts" / "python.exe"
        pip = venv_path / "Scripts" / "pip.exe"
    else:
        python = venv_path / "bin" / "python"
        pip = venv_path / "bin" / "pip"
    return python, pip


def upgrade_pip(python_bin: Path) -> None:
    """Upgrade pip, setuptools, wheel."""
    _section("Step 2 — Upgrading pip / setuptools / wheel")
    _run([str(python_bin), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    print("  ✓ pip, setuptools, wheel upgraded.")


def install_requirements(python_bin: Path) -> float:
    """Install all requirements from requirements.txt."""
    _section("Step 3 — Installing Requirements")
    if not REQUIREMENTS.exists():
        raise FileNotFoundError(f"requirements.txt not found at {REQUIREMENTS}")

    print(f"  Installing from: {REQUIREMENTS}\n")
    t0 = time.time()
    _run([str(python_bin), "-m", "pip", "install", "-r", str(REQUIREMENTS)])
    elapsed = time.time() - t0
    print(f"\n  ✓ All requirements installed in {elapsed:.1f}s.")
    return elapsed


def verify_packages(python: Path) -> Dict[str, Tuple[bool, str]]:
    """Import each critical package inside the venv and capture its version."""
    _section("Step 4 — Verifying Package Installations")
    results: Dict[str, Tuple[bool, str]] = {}

    for pkg_name, import_name in VERIFY_PACKAGES:
        cmd = [
            str(python),
            "-c",
            (
                f"import {import_name}; "
                f"v = getattr({import_name}, '__version__', 'unknown'); "
                f"print(v)"
            ),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if proc.returncode == 0:
                version = proc.stdout.strip()
                results[pkg_name] = (True, version)
                print(f"  ✓  {pkg_name:<25} {version}")
            else:
                results[pkg_name] = (False, proc.stderr.strip()[:60])
                print(f"  ✗  {pkg_name:<25} FAILED — {proc.stderr.strip()[:60]}")
        except subprocess.TimeoutExpired:
            results[pkg_name] = (False, "timeout")
            print(f"  ✗  {pkg_name:<25} TIMEOUT")
        except Exception as exc:
            results[pkg_name] = (False, str(exc))
            print(f"  ✗  {pkg_name:<25} ERROR: {exc}")

    return results


def print_summary(
    venv_path: Path,
    results: Dict[str, Tuple[bool, str]],
    elapsed: float,
) -> None:
    """Print a human-friendly summary report."""
    _section("Summary Report")

    ok = [k for k, (s, _) in results.items() if s]
    fail = [k for k, (s, _) in results.items() if not s]

    print(f"  Platform       : {platform.system()} {platform.machine()}")
    print(f"  Python Version : {sys.version.split()[0]}")
    print(f"  Venv Path      : {venv_path}")
    print(f"  Install Time   : {elapsed:.1f}s")
    print(f"  Packages OK    : {len(ok)} / {len(results)}")

    if fail:
        print(f"\n  ⚠  Failed packages ({len(fail)}):")
        for pkg in fail:
            _, msg = results[pkg]
            print(f"      • {pkg}: {msg}")
    else:
        print("\n  ✓ All critical packages verified successfully!")

    print("\n  ── Activation Commands ─────────────────────────────────────────")
    if platform.system() == "Windows":
        print(f"     {venv_path}\\Scripts\\activate")
    else:
        print(f"     source {venv_path}/bin/activate")

    print("\n  ── Quick Start ─────────────────────────────────────────────────")
    print("     python scripts/download_data.py")
    print("     python scripts/preprocess.py")
    print("     python scripts/train.py")
    print("     python scripts/evaluate.py")
    print("     python scripts/forecast.py")
    print("     python scripts/generate_report.py")
    print("═" * 70 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create virtual environment for Weather Forecasting System"
    )
    parser.add_argument(
        "--venv-name",
        default="weather_env",
        help="Name of the virtual environment directory (default: weather_env)",
    )
    parser.add_argument(
        "--python",
        default="python",
        help="Python executable to use (default: python)",
    )
    args = parser.parse_args()

    print("\n" + "╔" + "═" * 68 + "╗")
    print("║       Weather Forecasting System — Environment Setup           ║")
    print("╚" + "═" * 68 + "╝")

    venv_path = create_venv(args.venv_name, args.python)
    python_exe, pip_exe = get_venv_executables(venv_path)

    upgrade_pip(python_exe)
    elapsed = install_requirements(python_exe)
    results = verify_packages(python_exe)
    print_summary(venv_path, results, elapsed)

    failed = [k for k, (s, _) in results.items() if not s]
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
