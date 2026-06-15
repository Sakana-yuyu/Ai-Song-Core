"""
Install fairseq from the One-sixth fork, handling Windows symlink and MSVC issues.

Usage (from project root with MSVC env):
    python scripts/install_fairseq.py

Or via batch (auto-detects MSVC):
    build_fairseq.bat

The script:
  1. Clones the fork to %TEMP%\\fairseq (or reuses existing clone)
  2. Copies examples/ into fairseq/examples/ (avoids os.symlink on Windows)
  3. Patches setup.py to skip symlink
  4. Installs with --no-deps (bypasses omegaconf<2.1 metadata conflict)
  5. Installs runtime deps (hydra-core, bitarray, regex, sacrebleu)
  6. Verifies import
"""
import os, sys, subprocess, shutil, pathlib

MIRROR = "https://mirrors.aliyun.com/pypi/simple"
MIRROR_HOST = "mirrors.aliyun.com"
REPO_URL = "https://github.com/One-sixth/fairseq.git"
FAIRSEQ_DIR = os.path.join(os.environ.get("TEMP", "/tmp"), "fairseq")

ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
WHEELS_DIR = ROOT / "dist" / "wheels"


def run(cmd, **kw):
    print(f"  > {cmd}")
    kw.setdefault("shell", True)
    return subprocess.run(cmd, **kw)


def pip_install(*args):
    return run(f'"{VENV_PY}" -m pip install {" ".join(args)} '
               f'-i {MIRROR} --trusted-host {MIRROR_HOST}')


def try_wheel_first(package_name):
    """If a pre-built wheel exists in dist/wheels, install that instead."""
    if not WHEELS_DIR.exists():
        return False
    for whl in WHEELS_DIR.glob(f"{package_name}*.whl"):
        print(f"  Found pre-built wheel: {whl.name}")
        r = run(f'"{VENV_PY}" -m pip install "{whl}" --no-deps')
        if r.returncode == 0:
            print(f"  Installed from wheel: {whl.name}")
            return True
    return False


def main():
    # Prefer pre-built wheel
    if try_wheel_first("fairseq"):
        print("[OK] fairseq installed from pre-built wheel")
    else:
        print("[1] No pre-built wheel found, building from source...")
        build_from_source()

    # Install runtime deps
    print("[deps] Installing fairseq runtime dependencies...")
    pip_install("hydra-core", "bitarray", "regex", "sacrebleu>=1.4.12")

    # Verify
    print("[verify] Testing import...")
    r = run(f'"{VENV_PY}" -c "import fairseq; print(\'fairseq version:\', fairseq.__version__)"')
    if r.returncode == 0:
        print("fairseq installed successfully!")
    else:
        print("ERROR: fairseq import failed")
        sys.exit(1)


def build_from_source():
    # Clone if needed
    if not os.path.isfile(os.path.join(FAIRSEQ_DIR, "setup.py")):
        print(f"  Cloning {REPO_URL} -> {FAIRSEQ_DIR}")
        run(f'git clone --depth 1 {REPO_URL} "{FAIRSEQ_DIR}"')
    else:
        print(f"  Using existing clone at {FAIRSEQ_DIR}")

    # Copy examples
    src = os.path.join(FAIRSEQ_DIR, "examples")
    dst = os.path.join(FAIRSEQ_DIR, "fairseq", "examples")
    if os.path.isdir(src) and not os.path.isdir(dst):
        print("  Copying examples -> fairseq/examples")
        shutil.copytree(src, dst)

    # Patch setup.py
    setup_py = os.path.join(FAIRSEQ_DIR, "setup.py")
    if os.path.exists(setup_py):
        text = pathlib.Path(setup_py).read_text("utf-8")
        text = text.replace(
            'os.symlink(os.path.join("..", "examples"), fairseq_examples)',
            'pass  # symlink skipped'
        )
        text = text.replace('os.unlink(fairseq_examples)', 'pass  # cleanup skipped')
        pathlib.Path(setup_py).write_text(text, "utf-8")
        print("  Patched setup.py")

    # Install with --no-deps
    print("  Installing (no-deps)...")
    r = run(f'"{VENV_PY}" -m pip install "{FAIRSEQ_DIR}" --no-deps '
            f'-i {MIRROR} --trusted-host {MIRROR_HOST}')
    if r.returncode != 0:
        print(f"  FAILED (exit {r.returncode})")
        sys.exit(1)


if __name__ == "__main__":
    main()
