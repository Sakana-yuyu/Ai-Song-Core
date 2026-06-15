#!/usr/bin/env python3
"""
Upload complete offline packs to ModelScope under offline-packs/.

Requires:
  pip install modelscope
  set ASC_MODELSCOPE_ACCESS_TOKEN=...

The desktop bootstrap downloads packs from:
  https://modelscope.cn/models/moyun520/Ai-Song-Creater-runtime/resolve/master/offline-packs/<name>.zip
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
    parser = argparse.ArgumentParser(description="Upload offline packs to ModelScope")
    parser.add_argument("--repo-id", default="moyun520/Ai-Song-Creater-runtime")
    parser.add_argument(
        "--packs-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "dist" / "offline-packs",
    )
    parser.add_argument(
        "--file",
        type=Path,
        action="append",
        default=[],
        help="Upload specific pack file(s); repeatable. Defaults to all *.zip in --packs-dir.",
    )
    parser.add_argument("--visibility", type=int, default=5, help="5=public, 1=private")
    parser.add_argument("--license", default="Apache-2.0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.file:
        files = [f.resolve() for f in args.file]
    else:
        packs_dir = args.packs_dir.resolve()
        if not packs_dir.is_dir():
            raise SystemExit(f"packs dir not found: {packs_dir}")
        files = sorted(packs_dir.glob("*.zip"))
    if not files:
        raise SystemExit("no offline pack files to upload")

    for f in files:
        if not f.is_file():
            raise SystemExit(f"pack file not found: {f}")

    if args.dry_run:
        print(f"dry-run repo_id={args.repo_id}")
        for f in files:
            print(f"dry-run upload {f}  ->  offline-packs/{f.name}  ({f.stat().st_size} bytes)")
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
        pass

    for f in files:
        path_in_repo = f"offline-packs/{f.name}"
        print(f"uploading {f.name} ({f.stat().st_size} bytes) -> {path_in_repo} ...", flush=True)
        api.upload_file(
            path_or_fileobj=str(f),
            path_in_repo=path_in_repo,
            repo_id=args.repo_id,
            token=token,
            repo_type="model",
            revision="master",
            commit_message=f"Upload offline pack {f.name}",
            commit_description=f"Add complete offline pack {f.name} (runtime + lock deps + model weights).",
        )
        print(f"  done: {args.repo_id}:{path_in_repo}", flush=True)

    print(f"uploaded {len(files)} offline pack(s) to {args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
