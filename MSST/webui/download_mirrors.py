import os
import re
from typing import Iterable

import requests


MIRROR_MODELSCOPE = "modelscope.cn"
MIRROR_HF = "huggingface.co"
MIRROR_HF_MIRROR = "hf-mirror.com"

_MSST_MOYUN520_MODELS = {
    "HP2_all_vocals.pth",
    "HP3_all_vocals.pth",
    "HP5_only_main_vocal.pth",
    "VR-DeEchoAggressive.pth",
    "VR-DeEchoDeReverb.pth",
    "VR-DeEchoNormal.pth",
}


def normalize_preferred_mirror(value: str | None, language: str | None = None) -> str:
    if value in {MIRROR_MODELSCOPE, MIRROR_HF, MIRROR_HF_MIRROR}:
        return value
    language = (language or "").lower()
    if language.startswith("zh"):
        return MIRROR_MODELSCOPE
    return MIRROR_HF_MIRROR


def get_hf_endpoint(preferred: str | None, language: str | None = None) -> str:
    mirror = normalize_preferred_mirror(preferred, language)
    if mirror == MIRROR_HF:
        return f"https://{MIRROR_HF}"
    return f"https://{MIRROR_HF_MIRROR}"


def canonical_hf_url(raw_url: str) -> str:
    if raw_url.startswith(f"https://{MIRROR_HF}/"):
        return raw_url
    if raw_url.startswith(f"https://{MIRROR_HF_MIRROR}/"):
        return raw_url.replace(f"https://{MIRROR_HF_MIRROR}/", f"https://{MIRROR_HF}/", 1)
    matched = re.search(r"modelscope\.cn/models/[^/]+/MSST-WebUI/resolve/master/(.+)", raw_url)
    if matched:
        return f"https://{MIRROR_HF}/Sucial/MSST-WebUI/resolve/main/{matched.group(1)}"
    return raw_url


def to_modelscope_url(raw_url: str) -> str | None:
    hf_url = canonical_hf_url(raw_url)
    matched = re.search(r"huggingface\.co/[^/]+/MSST-WebUI/resolve/main/(.+)", hf_url)
    if not matched:
        return None
    file_path = matched.group(1)
    filename = file_path.rsplit("/", 1)[-1]
    repo = "moyun520/MSST-WebUI" if filename in _MSST_MOYUN520_MODELS else "virtual-singer/MSST-WebUI"
    return f"https://{MIRROR_MODELSCOPE}/models/{repo}/resolve/master/{file_path}"


def build_candidate_urls(raw_url: str, preferred: str | None, language: str | None = None) -> list[str]:
    if not raw_url:
        return []

    preferred_mirror = normalize_preferred_mirror(preferred, language)
    hf_url = canonical_hf_url(raw_url)
    candidates: list[tuple[str, str]] = []

    if hf_url.startswith(f"https://{MIRROR_HF}/"):
        modelscope_url = to_modelscope_url(hf_url)
        if modelscope_url:
            candidates.append((MIRROR_MODELSCOPE, modelscope_url))
        candidates.append((MIRROR_HF_MIRROR, hf_url.replace(f"https://{MIRROR_HF}/", f"https://{MIRROR_HF_MIRROR}/", 1)))
        candidates.append((MIRROR_HF, hf_url))
    else:
        candidates.append(("direct", raw_url))

    ordered = sorted(
        candidates,
        key=lambda item: (
            0 if item[0] == preferred_mirror else 1,
            0 if item[0] == MIRROR_MODELSCOPE else 1,
            0 if item[0] == MIRROR_HF_MIRROR else 1,
        ),
    )

    urls: list[str] = []
    seen: set[str] = set()
    for _, url in ordered:
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def pick_display_url(raw_url: str, preferred: str | None, language: str | None = None) -> str:
    candidates = build_candidate_urls(raw_url, preferred, language)
    return candidates[0] if candidates else raw_url


def download_with_fallback(
    raw_url: str,
    path: str,
    preferred: str | None,
    language: str | None = None,
    *,
    timeout: int = 120,
    chunk_size: int = 8192,
    logger=None,
) -> tuple[str, list[str]]:
    candidates = build_candidate_urls(raw_url, preferred, language)
    if not candidates:
        raise RuntimeError("empty download url")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp_path = path + ".part"
    errors: list[str] = []

    for url in candidates:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            if logger:
                logger.info(f"Downloading from {url}")
            with requests.get(url, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                with open(temp_path, "wb") as output:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            output.write(chunk)
            os.replace(temp_path, path)
            return url, candidates
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            if logger:
                logger.warning(f"Download failed via {url}: {exc}")
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    raise RuntimeError(" | ".join(errors))


def iter_candidate_urls(raw_urls: Iterable[str], preferred: str | None, language: str | None = None) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for raw_url in raw_urls:
        for url in build_candidate_urls(raw_url, preferred, language):
            if url not in seen:
                seen.add(url)
                ordered.append(url)
    return ordered
