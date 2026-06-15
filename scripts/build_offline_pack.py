#!/usr/bin/env python3
"""
Assemble COMPLETE per-flavor offline packs for Ai-Song-Creater.

A "complete" pack lets the desktop client finish bootstrap with zero further
downloads after import. Each pack contains, for one GPU flavor:

  RESOURCE-PACK.json                         <- manifest of bundled artifacts
  windows-x64/python/<cpython tarball>       <- python-runtime
  windows-x64/pip/get-pip.py                 <- get-pip
  windows-x64/torch/<flavor>/<wheelhouse>    <- torch wheelhouse for THIS flavor
  windows-x64/wheels/<common wheelhouse>     <- locked deps (full, ~768MB)
  windows-x64/manifest/runtime-fallback-manifest.json
  assets/<asset.dest> ...                    <- model weights (optional)

The runtime artifacts are taken from <runtime-root> (the output of
build_runtime_fallback_assets.py). Model weights are taken from
<assets-root> (e.g. an installed E:\\Ai-Song-Creater tree). Checksums are
verified against frontend/src-tauri/resources/manifest.json so that BOTH the
cloud-pack download path and the manual import path accept the pack.

Usage:
  python scripts/build_offline_pack.py \
      --runtime-root runtime-fallback-build/windows-x64 \
      --assets-root  E:/Ai-Song-Creater \
      --flavor cu121 \
      --out dist/offline-packs

  # all flavors at once, skip model weights:
  python scripts/build_offline_pack.py --flavor all --no-assets
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

FLAVORS = ("cu121", "cu128", "cpu")

# runtime_fallbacks ids that belong in every pack (besides the flavor torch one)
COMMON_RUNTIME_IDS = ("python-runtime", "get-pip", "common-wheelhouse")
TORCH_ID = {
    "cu121": "torch-cu121-wheelhouse",
    "cu128": "torch-cu128-wheelhouse",
    "cpu": "torch-cpu-wheelhouse",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def humansize(n: int) -> str:
    f = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if f < 1024 or unit == "GB":
            return f"{f:.1f}{unit}"
        f /= 1024
    return f"{f:.1f}GB"


def collect_pack_artifacts(repo_fallbacks: dict, flavor: str) -> list[dict]:
    """Return the ordered list of runtime_fallback entries to bundle."""
    ids = list(COMMON_RUNTIME_IDS)
    ids.insert(2, TORCH_ID[flavor])  # python, get-pip, torch, common
    artifacts = []
    for fid in ids:
        entry = repo_fallbacks.get(fid)
        if not entry:
            raise SystemExit(f"manifest runtime_fallbacks missing id: {fid}")
        artifacts.append({"id": fid, **entry})
    return artifacts


def verify_against_manifest(
    runtime_root: Path, artifacts: list[dict], strict: bool
) -> list[tuple[dict, Path]]:
    """Locate each artifact under runtime_root and (optionally) verify sha256."""
    resolved: list[tuple[dict, Path]] = []
    for art in artifacts:
        # dest is "windows-x64/...": strip the leading platform dir since
        # runtime_root already points at .../windows-x64
        dest_rel = Path(art["dest"])
        parts = dest_rel.parts
        if parts and parts[0] == runtime_root.name:
            dest_rel = Path(*parts[1:])
        path = runtime_root / dest_rel
        if not path.is_file():
            raise SystemExit(
                f"[{art['id']}] artifact not found: {path}\n"
                f"  (build it first with build_runtime_fallback_assets.py)"
            )
        actual_size = path.stat().st_size
        expected_size = art.get("size_bytes", 0)
        if expected_size and actual_size != expected_size:
            msg = (
                f"[{art['id']}] size mismatch: have {humansize(actual_size)} "
                f"({actual_size}) expected {humansize(expected_size)} ({expected_size})"
            )
            if strict:
                raise SystemExit(msg + "\n  re-run build_runtime_fallback_assets.py --update-manifest-json")
            print("WARN " + msg)
        expected_sha = (art.get("sha256") or "").upper()
        if expected_sha:
            actual_sha = sha256_file(path)
            if actual_sha != expected_sha:
                msg = f"[{art['id']}] sha256 mismatch:\n  have {actual_sha}\n  want {expected_sha}"
                if strict:
                    raise SystemExit(msg + "\n  re-run build_runtime_fallback_assets.py --update-manifest-json")
                print("WARN " + msg)
        resolved.append((art, path))
        print(f"  ok  {art['id']:<26} {humansize(actual_size):>9}  {path.name}")
    return resolved


def collect_assets(
    repo_manifest: dict, assets_root: Path | None, required_only: bool
) -> list[tuple[dict, Path]]:
    if assets_root is None:
        return []
    found: list[tuple[dict, Path]] = []
    missing: list[str] = []
    for asset in repo_manifest.get("assets", []):
        if required_only and not asset.get("required", False):
            continue
        src = assets_root / asset["dest"]
        if src.is_file():
            found.append((asset, src))
        elif asset.get("required", False):
            missing.append(asset["dest"])
    if missing:
        print("WARN missing REQUIRED model weights (pack will be incomplete):")
        for m in missing:
            print(f"      - {m}")
    return found


def build_pack(
    flavor: str,
    runtime_root: Path,
    repo_manifest: dict,
    assets_root: Path | None,
    out_dir: Path,
    required_only: bool,
    strict: bool,
) -> Path:
    print(f"\n=== building offline pack: {flavor} ===")
    repo_fallbacks = repo_manifest["runtime_fallbacks"]["windows-x86_64"]
    artifacts = collect_pack_artifacts(repo_fallbacks, flavor)

    print("runtime artifacts:")
    resolved = verify_against_manifest(runtime_root, artifacts, strict)

    # Runtime fallback manifest json (informational; copied verbatim)
    rf_manifest_src = runtime_root / "manifest" / "runtime-fallback-manifest.json"

    assets = collect_assets(repo_manifest, assets_root, required_only)
    if assets:
        total = sum(p.stat().st_size for _, p in assets)
        print(f"model weights: {len(assets)} files, {humansize(total)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    pack_path = out_dir / f"Ai-Song-Creater-runtime-{flavor}-windows-x64.zip"
    if pack_path.exists():
        pack_path.unlink()

    resource_pack = {
        "profile": flavor,
        "torchChannel": flavor,
        "platform": "windows-x64",
        "generatedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "importsWith": "asc_import_runtime_resource_pack",
        "artifacts": [
            {
                "id": art["id"],
                "description": art.get("description", ""),
                "dest": art["dest"],
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for art, path in resolved
        ],
        "assets": [
            {
                "id": asset["id"],
                "dest": f"assets/{asset['dest']}",
                "sha256": (asset.get("sha256") or "").upper(),
                "size_bytes": src.stat().st_size,
            }
            for asset, src in assets
        ],
    }

    print(f"writing {pack_path.name} ...")
    with ZipFile(pack_path, "w", compression=ZIP_DEFLATED, compresslevel=1) as zf:
        zf.writestr("RESOURCE-PACK.json", json.dumps(resource_pack, indent=2, ensure_ascii=False))
        for art, path in resolved:
            zf.write(path, art["dest"])
        if rf_manifest_src.is_file():
            zf.write(rf_manifest_src, "windows-x64/manifest/runtime-fallback-manifest.json")
        for asset, src in assets:
            zf.write(src, f"assets/{asset['dest']}")

    print(f"DONE {pack_path}  ({humansize(pack_path.stat().st_size)})")
    return pack_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble complete offline packs")
    root_default = Path(__file__).resolve().parents[1]
    parser.add_argument("--root", type=Path, default=root_default)
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=None,
        help="Path to runtime-fallback-build/windows-x64 (built artifacts)",
    )
    parser.add_argument(
        "--assets-root",
        type=Path,
        default=None,
        help="Path to a tree containing model weights at <asset.dest> (e.g. E:/Ai-Song-Creater)",
    )
    parser.add_argument("--no-assets", action="store_true", help="Do not bundle model weights")
    parser.add_argument(
        "--required-only",
        action="store_true",
        default=True,
        help="Bundle only required model weights (default)",
    )
    parser.add_argument("--all-assets", action="store_true", help="Bundle all model weights incl. optional")
    parser.add_argument("--flavor", default="cu121", help="cu121 | cu128 | cpu | all")
    parser.add_argument("--out", type=Path, default=None, help="Output dir (default <root>/dist/offline-packs)")
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="Warn instead of fail on checksum/size mismatch vs manifest.json",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    runtime_root = (args.runtime_root or (root / "runtime-fallback-build" / "windows-x64")).resolve()
    if not runtime_root.is_dir():
        raise SystemExit(f"runtime root not found: {runtime_root}")
    out_dir = (args.out or (root / "dist" / "offline-packs")).resolve()

    manifest_path = root / "frontend" / "src-tauri" / "resources" / "manifest.json"
    repo_manifest = load_json(manifest_path)

    assets_root = None if args.no_assets else args.assets_root
    if assets_root is not None:
        assets_root = assets_root.resolve()
        if not assets_root.is_dir():
            raise SystemExit(f"assets root not found: {assets_root}")
    required_only = not args.all_assets

    flavors = FLAVORS if args.flavor == "all" else (args.flavor,)
    for flavor in flavors:
        if flavor not in FLAVORS:
            raise SystemExit(f"unknown flavor: {flavor}")
        build_pack(
            flavor,
            runtime_root,
            repo_manifest,
            assets_root,
            out_dir,
            required_only,
            strict=not args.no_strict,
        )

    print(f"\nall packs written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
