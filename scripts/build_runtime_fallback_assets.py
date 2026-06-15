#!/usr/bin/env python3
"""
Build Windows x64 runtime fallback archives for Ai-Song-Creater.

Outputs:
  runtime-fallback-build/
    windows-x64/
      python/
      pip/
      torch/{cu121,cu128,cpu}/
      wheels/
      manifest/runtime-fallback-manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


GPU_CHANNEL_MATRIX = {
    "cu121": {
        "summary": "RTX 2050 及以上但不含 50 系的常规卡，以及已支持的 Ampere/Ada/Hopper 数据中心与工作站卡",
        "gpus": [
            "GeForce RTX 2050（按当前项目策略归入 cu121）",
            "GeForce RTX 2060 / 2070 / 2080",
            "GeForce RTX 3050 / 3050 Ti / 3060 / 3070 / 3080 / 3090",
            "GeForce RTX 4050 / 4060 / 4070 / 4080 / 4090",
            "RTX A2000 / A3000 / A4000 / A5000 / A6000",
            "A2 / A10 / A16 / A30 / A40 / A100 / A800",
            "H100 / H200 / H800 / GH200",
            "L4 / L40 / L40S",
        ],
        "packages": {
            "torch": "2.5.1",
            "torchaudio": "2.5.1",
            "torchvision": "0.20.1",
        },
    },
    "cu128": {
        "summary": "RTX 50 系、Blackwell 工作站/数据中心卡",
        "gpus": [
            "GeForce RTX 5050 / 5060 / 5070 / 5080 / 5090",
            "RTX PRO Blackwell 系",
            "B100 / B200 / GB200",
        ],
        "packages": {
            "torch": "2.7.1",
            "torchaudio": "2.7.1",
            "torchvision": "0.22.0",
        },
    },
    "cpu": {
        "summary": "无可用 NVIDIA GPU，或驱动版本不满足 CUDA 通道要求时使用",
        "gpus": [
            "未检测到 NVIDIA GPU",
            "检测到 GPU 但驱动版本不满足对应 CUDA 通道要求",
            "显式设置 ASC_TORCH_FLAVOR=cpu",
        ],
        "packages": {
            "torch": "2.5.1",
            "torchaudio": "2.5.1",
            "torchvision": "0.20.1",
        },
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def stabilize_manifest_self_size(path: Path, payload: dict) -> dict:
    for _ in range(5):
        save_json(path, payload)
        current_size = path.stat().st_size
        recorded_size = payload["artifacts"]["runtime-fallback-manifest"].get("size_bytes", 0)
        if recorded_size == current_size:
            return payload
        payload["artifacts"]["runtime-fallback-manifest"]["size_bytes"] = current_size
    save_json(path, payload)
    return payload


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dest: Path) -> None:
    ensure_parent(dest)
    with urllib.request.urlopen(url) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f)


def run_checked(args: list[str], cwd: Path) -> None:
    proc = subprocess.run(args, cwd=str(cwd), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(args)}")


def zip_directory(src_dir: Path, dest_zip: Path) -> None:
    ensure_parent(dest_zip)
    if dest_zip.exists():
        dest_zip.unlink()
    with ZipFile(dest_zip, "w", compression=ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(src_dir.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(src_dir))


def requirement_package_name(line: str) -> str | None:
    trimmed = line.strip()
    if not trimmed or trimmed.startswith("#") or trimmed.startswith("-"):
        return None
    if "@" in trimmed:
        left, _ = trimmed.split("@", 1)
        name = left.strip()
    else:
        name = re.split(r"[=<>!;\[]", trimmed, maxsplit=1)[0].strip()
    return name.lower().replace("_", "-") if name else None


def write_common_wheelhouse_requirements(root: Path, build_root: Path) -> Path:
    lock_path = root / "backend" / "requirements.lock"
    if not lock_path.is_file():
        raise RuntimeError(f"lock requirements not found: {lock_path}")

    skip_packages = {
        "fairseq",
        "pesq",
        "diffq",
        "torch",
        "torchaudio",
        "torchvision",
    }
    lines: list[str] = []
    for raw in lock_path.read_text(encoding="utf-8").splitlines():
        package = requirement_package_name(raw)
        if package and package in skip_packages:
            continue
        lines.append(raw)

    req_path = build_root / "tmp" / "requirements-common-wheelhouse.txt"
    ensure_parent(req_path)
    req_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return req_path


def materialize_torch_wheelhouse(
    root: Path,
    build_root: Path,
    channel: str,
    req_rel: str,
) -> Path:
    wheel_dir = build_root / "tmp" / f"wheelhouse-{channel}"
    if wheel_dir.exists():
        shutil.rmtree(wheel_dir)
    wheel_dir.mkdir(parents=True, exist_ok=True)

    req_path = root / req_rel
    run_checked(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--only-binary=:all:",
            "--platform",
            "win_amd64",
            "--implementation",
            "cp",
            "--python-version",
            "3.11",
            "--abi",
            "cp311",
            "-r",
            str(req_path),
            "-d",
            str(wheel_dir),
        ],
        root,
    )

    if not any(wheel_dir.glob("*.whl")):
        raise RuntimeError(f"no wheels downloaded for {channel}")

    out_zip = build_root / "windows-x64" / "torch" / channel / f"wheelhouse-{channel}-py311-win64.zip"
    zip_directory(wheel_dir, out_zip)
    return out_zip


def _lock_pinned_versions(lock_path: Path) -> dict[str, str]:
    """Return a mapping of normalized package name -> pinned version from a
    requirements lock file (e.g. ``numpy==1.26.4`` -> ``{"numpy": "1.26.4"}``).
    Only exact ``==`` pins are captured."""
    versions: dict[str, str] = {}
    if not lock_path.is_file():
        return versions
    for raw in lock_path.read_text(encoding="utf-8").splitlines():
        trimmed = raw.strip()
        if not trimmed or trimmed.startswith("#") or trimmed.startswith("-"):
            continue
        package = requirement_package_name(trimmed)
        if not package:
            continue
        m = re.search(r"==\s*([0-9A-Za-z.\-+!]+)", trimmed)
        if m:
            versions[package] = m.group(1)
    return versions


def _pinned_requirement(raw_line: str, package: str | None, lock_versions: dict[str, str]) -> str:
    """Normalize a requirement line to a strict ``name==version`` pin.

    If the line already carries an exact pin it is returned unchanged. If the
    line is unversioned but the lock pins it, we synthesize ``name==<locked>``
    so downloads can never drift to a different version (the original bug pulled
    ``pyworld-0.3.2`` sdist while the lock requires ``0.3.4``)."""
    if not package:
        return raw_line.strip()
    if "==" in raw_line:
        return raw_line.strip()
    version = lock_versions.get(package)
    if version:
        return f"{package}=={version}"
    return raw_line.strip()


def _package_has_any_wheel(requirement: str) -> bool:
    """Return True if the pinned package publishes any wheel (binary or
    universal) on PyPI for the current/any Python. Used to decide whether a
    source-sdist fallback is acceptable: packages that publish wheels must be
    installed as wheels, never as sdists, in an offline wheelhouse."""
    name = requirement_package_name(requirement)
    if not name:
        return True
    m = re.search(r"==\s*([0-9A-Za-z.\-+!]+)", requirement)
    version = m.group(1) if m else None
    try:
        import json as _json
        import urllib.request as _urlreq

        with _urlreq.urlopen(
            f"https://pypi.org/pypi/{name}/json", timeout=15
        ) as resp:
            payload = _json.loads(resp.read().decode("utf-8"))
    except Exception:
        # Network unavailable: be conservative and assume a wheel exists so we
        # refuse the sdist fallback (the safe choice — a missing wheel will
        # surface as an explicit download error above).
        return True

    candidate_files: list[dict] = []
    if version:
        candidate_files = payload.get("releases", {}).get(version, []) or []
        # ``info`` reflects the latest release, not necessarily our pin.
        if not candidate_files and payload.get("info", {}).get("version") == version:
            candidate_files = list(payload.get("urls", []) or [])
    if not candidate_files:
        # Fall back to the latest release's files.
        candidate_files = list(payload.get("info", {}).get("urls", []) or []) or list(
            payload.get("urls", []) or []
        )
    return any(str(f.get("filename", "")).endswith(".whl") for f in candidate_files)


def materialize_common_wheelhouse(root: Path, build_root: Path) -> Path:
    src_dir = root / "dist" / "wheels"
    if not src_dir.is_dir():
        raise RuntimeError(f"common wheels directory not found: {src_dir}")

    wheel_dir = build_root / "tmp" / "wheelhouse-common"
    if wheel_dir.exists():
        shutil.rmtree(wheel_dir)
    wheel_dir.mkdir(parents=True, exist_ok=True)

    for wheel in sorted(src_dir.glob("*.whl")):
        shutil.copy2(wheel, wheel_dir / wheel.name)

    req_path = write_common_wheelhouse_requirements(root, build_root)
    lock_versions = _lock_pinned_versions(root / "backend" / "requirements.lock")
    for raw in req_path.read_text(encoding="utf-8").splitlines():
        trimmed = raw.strip()
        if not trimmed or trimmed.startswith("#") or trimmed.startswith("-"):
            continue

        # Drive every download from the exact pinned requirement (e.g.
        # "pyworld==0.3.4") so we never silently pull a different version
        # such as the wrong sdist that originally slipped into the wheelhouse.
        package = requirement_package_name(trimmed)
        pinned = _pinned_requirement(trimmed, package, lock_versions)

        # Pass 1: binary-only, target platform (cp311 win_amd64).
        primary_args = [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--no-deps",
            "--only-binary=:all:",
            "--platform",
            "win_amd64",
            "--implementation",
            "cp",
            "--python-version",
            "3.11",
            "--abi",
            "cp311",
            "--dest",
            str(wheel_dir),
            "--find-links",
            str(src_dir),
            pinned,
        ]
        primary = subprocess.run(primary_args, cwd=str(root), check=False)
        if primary.returncode == 0:
            continue

        # Pass 2: binary-only but allow universal py3-none-any wheels too, so
        # pure-Python packages can still be fetched as wheels. C extensions
        # (pyworld, faiss, av, ...) which publish platform wheels must satisfy
        # this pass — we never fall back to a source sdist for them, because an
        # sdist in an offline wheelhouse forces every end user to have a
        # working MSVC toolchain at install time (the exact failure mode that
        # broke pyworld offline installs).
        universal_args = [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--no-deps",
            "--only-binary=:all:",
            "--platform",
            "win_amd64",
            "--implementation",
            "cp",
            "--python-version",
            "3.11",
            "--abi",
            "cp311",
            "--platform",
            "any",
            "--implementation",
            "py",
            "--python-version",
            "3.11",
            "--abi",
            "none",
            "--dest",
            str(wheel_dir),
            "--find-links",
            str(src_dir),
            pinned,
        ]
        universal = subprocess.run(universal_args, cwd=str(root), check=False)
        if universal.returncode == 0:
            continue

        # Pass 3 (last resort): source sdist. Only acceptable for packages
        # that publish no wheel at all (pure-Python projects). The sdist must
        # match the pinned version — a version mismatch means the binary wheel
        # genuinely exists but download flaked, and we'd rather fail loudly
        # than ship the wrong artifact.
        has_any_wheel = _package_has_any_wheel(pinned)
        if has_any_wheel:
            raise RuntimeError(
                f"required binary wheel not available for {pinned}: "
                f"refusing to fall back to a source sdist (this would break "
                f"offline installs on machines without a C toolchain)"
            )

        fallback_args = [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--no-deps",
            "--no-binary=:all:",
            "--dest",
            str(wheel_dir),
            "--find-links",
            str(src_dir),
            pinned,
        ]
        fallback = subprocess.run(fallback_args, cwd=str(root), check=False)
        if fallback.returncode != 0:
            raise RuntimeError(f"failed to download common dependency: {pinned}")

    run_checked(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--only-binary=:all:",
            "--platform",
            "win_amd64",
            "--implementation",
            "cp",
            "--python-version",
            "3.11",
            "--abi",
            "cp311",
            "--dest",
            str(wheel_dir),
            "setuptools>=40.8.0",
            "wheel",
        ],
        root,
    )

    if not any(wheel_dir.iterdir()):
        raise RuntimeError("no common runtime artifacts were prepared")

    # Post-condition: every source sdist in the wheelhouse must match its
    # pinned lock version. A mismatched sdist (e.g. pyworld-0.3.2 when the lock
    # requires 0.3.4) cannot be installed offline and historically forced a
    # from-source build that fails without MSVC. Fail the build loudly here
    # rather than shipping a broken wheelhouse.
    bad_sdists: list[str] = []
    for entry in wheel_dir.iterdir():
        name = entry.name
        if entry.is_dir() or (not name.endswith(".tar.gz") and not name.endswith(".zip")):
            continue
        # Distinguish sdist archives from a (rare) zip-format wheel by looking
        # for a wheel filename pattern; real wheels look like
        # "name-version-pythontag-abitag-platformtag.whl" and end in .whl, so a
        # .zip/.tar.gz here is always an sdist.
        m = re.match(r"^(?P<pkg>[A-Za-z0-9_.\-]+)-(?P<ver>[0-9][A-Za-z0-9.\-+!]*)\.(?:tar\.gz|zip)$", name)
        if not m:
            continue
        pkg = m.group("pkg").lower().replace("_", "-")
        ver = m.group("ver")
        expected = lock_versions.get(pkg)
        if expected and expected != ver:
            bad_sdists.append(f"{name} (lock pins {pkg}=={expected})")
    if bad_sdists:
        raise RuntimeError(
            "source sdists in wheelhouse do not match pinned lock versions: "
            + "; ".join(bad_sdists)
        )

    out_zip = build_root / "windows-x64" / "wheels" / "wheelhouse-common-py311-win64.zip"
    zip_directory(wheel_dir, out_zip)
    return out_zip


def build_runtime_manifest(repo_manifest: dict, build_root: Path) -> dict:
    runtime_entries = repo_manifest["runtime_fallbacks"]["windows-x86_64"]
    generated: dict[str, dict] = {}

    for key, entry in runtime_entries.items():
        rel = Path(entry["dest"])
        artifact = build_root / rel
        payload = dict(entry)
        if artifact.is_file():
            payload["sha256"] = sha256_file(artifact)
            payload["size_bytes"] = artifact.stat().st_size
        generated[key] = payload

    return {
        "platform": "windows-x86_64",
        "repo_id": "moyun520/Ai-Song-Creater-runtime",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "gpu_channel_matrix": GPU_CHANNEL_MATRIX,
        "artifacts": generated,
    }


def maybe_update_repo_manifest(repo_manifest_path: Path, runtime_manifest: dict) -> None:
    payload = load_json(repo_manifest_path)
    entries = payload["runtime_fallbacks"]["windows-x86_64"]
    for key, artifact in runtime_manifest["artifacts"].items():
        if key == "runtime-fallback-manifest":
            entries[key]["sha256"] = ""
            entries[key]["size_bytes"] = artifact.get("size_bytes", 0)
            continue
        entries[key]["sha256"] = artifact.get("sha256", "")
        entries[key]["size_bytes"] = artifact.get("size_bytes", 0)
    save_json(repo_manifest_path, payload)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build runtime fallback assets")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory. Defaults to <root>/runtime-fallback-build",
    )
    parser.add_argument(
        "--update-manifest-json",
        action="store_true",
        help="Write generated sha256/size back to frontend/src-tauri/resources/manifest.json",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    output = (args.output or (root / "runtime-fallback-build")).resolve()
    manifest_path = root / "frontend" / "src-tauri" / "resources" / "manifest.json"
    repo_manifest = load_json(manifest_path)

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    python_src = (
        root
        / ".cache"
        / "downloads"
        / "cpython-3.11.9+20240814-x86_64-pc-windows-msvc-shared-install_only.tar.gz"
    )
    python_dest = output / "windows-x64" / "python" / python_src.name
    ensure_parent(python_dest)
    if python_src.is_file():
        shutil.copy2(python_src, python_dest)
    else:
        download_file(
            repo_manifest["python_runtime"]["platforms"]["windows-x86_64"]["url"],
            python_dest,
        )

    get_pip_dest = output / "windows-x64" / "pip" / "get-pip.py"
    download_file("https://bootstrap.pypa.io/get-pip.py", get_pip_dest)

    materialize_torch_wheelhouse(
        root,
        output,
        "cu121",
        repo_manifest["torch_requirements"]["cu121"],
    )
    materialize_torch_wheelhouse(
        root,
        output,
        "cu128",
        repo_manifest["torch_requirements"]["cu128"],
    )
    materialize_torch_wheelhouse(
        root,
        output,
        "cpu",
        repo_manifest["torch_requirements"]["cpu"],
    )
    materialize_common_wheelhouse(root, output)

    runtime_manifest = build_runtime_manifest(repo_manifest, output)
    runtime_manifest_path = output / "windows-x64" / "manifest" / "runtime-fallback-manifest.json"
    runtime_manifest["artifacts"]["runtime-fallback-manifest"]["sha256"] = ""
    runtime_manifest["artifacts"]["runtime-fallback-manifest"]["size_bytes"] = 0
    runtime_manifest = stabilize_manifest_self_size(runtime_manifest_path, runtime_manifest)

    if args.update_manifest_json:
        maybe_update_repo_manifest(manifest_path, runtime_manifest)

    print(f"runtime fallback assets built at: {output}")
    print(f"runtime fallback manifest: {runtime_manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
