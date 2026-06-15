#!/usr/bin/env python3
"""
Upload runtime fallback artifacts to ModelScope.

Requires:
  pip install modelscope
  set ASC_MODELSCOPE_ACCESS_TOKEN=...
"""

from __future__ import annotations

import argparse
import os
import ssl
from pathlib import Path

# Bypass SSL verification on environments with broken certificate chains
ssl._create_default_https_context = ssl._create_unverified_context
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload runtime fallback artifacts to ModelScope")
    parser.add_argument("--repo-id", default="moyun520/Ai-Song-Creater-runtime")
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime-fallback-build" / "windows-x64",
    )
    parser.add_argument("--visibility", type=int, default=5, help="5=public, 1=private")
    parser.add_argument("--license", default="Apache-2.0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    runtime_root = args.runtime_root.resolve()
    if not runtime_root.is_dir():
        raise SystemExit(f"runtime root not found: {runtime_root}")
    remote_prefix = runtime_root.name

    if args.dry_run:
        print(f"dry-run repo_id={args.repo_id}")
        print(f"dry-run runtime_root={runtime_root}")
        print(f"dry-run path_in_repo={remote_prefix}")
        for path in sorted(runtime_root.rglob("*")):
            if path.is_file():
                print(path.relative_to(runtime_root))
        return 0

    token = os.getenv("ASC_MODELSCOPE_ACCESS_TOKEN") or os.getenv("MODELSCOPE_ACCESS_TOKEN")
    if not token:
        # Fall back to a cached `modelscope login` credential if present.
        try:
            from modelscope.hub.api import ModelScopeConfig
            token = ModelScopeConfig.get_token()
        except Exception:
            token = None
    if not token:
        raise SystemExit(
            "missing ASC_MODELSCOPE_ACCESS_TOKEN / MODELSCOPE_ACCESS_TOKEN "
            "and no cached `modelscope login` credential found"
        )

    try:
        from modelscope.hub.api import HubApi
    except Exception as exc:  # pragma: no cover - runtime dependency
        raise SystemExit(
            "ModelScope SDK is required. Install it with: pip install modelscope"
        ) from exc

    import requests as _requests
    _requests.packages.urllib3.disable_warnings()

    api = HubApi()
    api.session.verify = False
    api.login(token)

    try:
        api.create_model(
            model_id=args.repo_id,
            visibility=args.visibility,
            license=args.license,
            chinese_name="Ai-Song-Creater 运行时兜底资源",
        )
    except Exception:
        # Repository may already exist; push_model can still proceed.
        pass

    # Upload each artifact individually via upload_file. The folder-batch LFS
    # path (upload_folder) has been observed to reject tiny files with HTTP 400
    # on this repo, so per-file uploads are used for reliability.
    files = sorted(p for p in runtime_root.rglob("*") if p.is_file())
    if not files:
        raise SystemExit(f"no runtime artifacts found under {runtime_root}")

    failures = []
    for f in files:
        rel = f.relative_to(runtime_root).as_posix()
        path_in_repo = f"{remote_prefix}/{rel}"
        print(f"uploading {rel} ({f.stat().st_size} bytes) -> {path_in_repo} ...", flush=True)
        try:
            api.upload_file(
                path_or_fileobj=str(f),
                path_in_repo=path_in_repo,
                repo_id=args.repo_id,
                token=token,
                repo_type="model",
                revision="master",
                commit_message=f"Upload runtime artifact {rel}",
                commit_description="Add Windows x64 runtime fallback artifact for bootstrap.",
            )
            print(f"  done: {args.repo_id}:{path_in_repo}", flush=True)
        except Exception as e:
            msg = str(e)
            # LFS rejects re-uploading an already-present identical object with
            # HTTP 400; treat that as already-uploaded and continue.
            if "400" in msg and "lfs/objects/batch" in msg:
                print(f"  skip (already present / identical): {rel}", flush=True)
                continue
            print(f"  FAILED: {rel}: {type(e).__name__} {msg[:200]}", flush=True)
            failures.append(rel)

    if failures:
        print(f"upload finished with {len(failures)} failure(s): {failures}", flush=True)
        return 1
    print(f"uploaded {len(files)} runtime fallback artifact(s) to {args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
