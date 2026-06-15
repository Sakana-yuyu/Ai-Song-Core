import os

import torch
from fairseq import checkpoint_utils

# PyTorch ≥2.5 的 torch.load 默认 weights_only=None，对非标准 checkpoint
# 会自动启用 weights_only=True，导致加载 fairseq 的 HuBERT checkpoint 时
# 报 UnpicklingError（fairseq.data.dictionary.Dictionary 等类不在白名单）。
# 把 fairseq 用到的类注册进 safe globals，即可正常加载。
try:
    from fairseq.data.dictionary import Dictionary
    torch.serialization.add_safe_globals([Dictionary])
except Exception:
    pass
# fairseq checkpoint 还可能引用以下类，一并注册（best-effort，不存在则跳过）
for _cls_path in (
    "fairseq.data.dictionary.Dictionary",
    "fairseq.tasks.hubert_pretraining.HubertPretrainingTask",
    "fairseq.data.data_utils.collate_tokens",
):
    try:
        _mod, _name = _cls_path.rsplit(".", 1)
        _obj = getattr(__import__(_mod, fromlist=[_name]), _name)
        torch.serialization.add_safe_globals([_obj])
    except Exception:
        pass


def get_index_path_from_model(sid):
    return next(
        (
            f
            for f in [
                os.path.join(root, name)
                for root, _, files in os.walk(os.getenv("index_root"), topdown=False)
                for name in files
                if name.endswith(".index") and "trained" not in name
            ]
            if sid.split(".")[0] in f
        ),
        "",
    )


def load_hubert(config):
    models, _, _ = checkpoint_utils.load_model_ensemble_and_task(
        ["assets/hubert/hubert_base.pt"],
        suffix="",
    )
    hubert_model = models[0]
    hubert_model = hubert_model.to(config.device)
    if config.is_half:
        hubert_model = hubert_model.half()
    else:
        hubert_model = hubert_model.float()
    return hubert_model.eval()
