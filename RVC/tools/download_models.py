import os
from pathlib import Path
import requests

HF_REPO_BASE = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/"
HF_MIRROR_BASE = "https://hf-mirror.com/lj1995/VoiceConversionWebUI/resolve/main/"
EXTRA_MIRROR_BASE = os.environ.get("RVC_EXTRA_MIRROR", "").strip()

BASE_DIR = Path(__file__).resolve().parent.parent


def _unique_candidates(*urls):
    result = []
    for url in urls:
        if not url or url in result:
            continue
        result.append(url)
    return result


RVC_DOWNLOAD_LINKS = _unique_candidates(HF_MIRROR_BASE, EXTRA_MIRROR_BASE, HF_REPO_BASE)


def dl_model(model_name, dir_name, links=None):
    candidates = links or RVC_DOWNLOAD_LINKS
    last_error = None
    for link in candidates:
        try:
            with requests.get(f"{link}{model_name}", stream=True, timeout=120) as r:
                r.raise_for_status()
                os.makedirs(os.path.dirname(dir_name / model_name), exist_ok=True)
                with open(dir_name / model_name, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
            print(f"Downloaded {model_name} via {link}")
            return
        except Exception as exc:
            last_error = exc
            print(f"Failed via {link}: {exc}")
    raise RuntimeError(f"Failed to download {model_name}: {last_error}")


if __name__ == "__main__":
    print("Downloading hubert_base.pt...")
    dl_model("hubert_base.pt", BASE_DIR / "assets/hubert")
    print("Downloading rmvpe.pt...")
    dl_model("rmvpe.pt", BASE_DIR / "assets/rmvpe")
    print("Downloading rmvpe.onnx...")
    dl_model(
        "rmvpe.onnx",
        BASE_DIR / "assets/rmvpe",
        RVC_DOWNLOAD_LINKS,
    )

    rvc_models_dir = BASE_DIR / "assets/pretrained"

    print("Downloading pretrained models:")

    model_names = [
        "D32k.pth",
        "D40k.pth",
        "D48k.pth",
        "G32k.pth",
        "G40k.pth",
        "G48k.pth",
        "f0D32k.pth",
        "f0D40k.pth",
        "f0D48k.pth",
        "f0G32k.pth",
        "f0G40k.pth",
        "f0G48k.pth",
    ]
    for model in model_names:
        print(f"Downloading {model}...")
        dl_model(model, rvc_models_dir, [f"{link}pretrained/" for link in RVC_DOWNLOAD_LINKS])

    rvc_models_dir = BASE_DIR / "assets/pretrained_v2"

    print("Downloading pretrained models v2:")

    for model in model_names:
        print(f"Downloading {model}...")
        dl_model(model, rvc_models_dir, [f"{link}pretrained_v2/" for link in RVC_DOWNLOAD_LINKS])

    print("Downloading uvr5_weights:")

    rvc_models_dir = BASE_DIR / "assets/uvr5_weights"

    model_names = [
        "HP2-%E4%BA%BA%E5%A3%B0vocals%2B%E9%9D%9E%E4%BA%BA%E5%A3%B0instrumentals.pth",
        "HP2_all_vocals.pth",
        "HP3_all_vocals.pth",
        "HP5-%E4%B8%BB%E6%97%8B%E5%BE%8B%E4%BA%BA%E5%A3%B0vocals%2B%E5%85%B6%E4%BB%96instrumentals.pth",
        "HP5_only_main_vocal.pth",
        "VR-DeEchoAggressive.pth",
        "VR-DeEchoDeReverb.pth",
        "VR-DeEchoNormal.pth",
    ]
    for model in model_names:
        print(f"Downloading {model}...")
        dl_model(model, rvc_models_dir, [f"{link}uvr5_weights/" for link in RVC_DOWNLOAD_LINKS])

    print("All models downloaded!")
