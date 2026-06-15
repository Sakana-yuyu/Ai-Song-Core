"""Runtime compatibility patches for bundled upstream AI projects."""

from __future__ import annotations


def patch_numpy_legacy_aliases() -> None:
    """Restore NumPy aliases removed in NumPy 2 for legacy upstream code.

    MSST/UVR/RVC include older modules that still reference aliases such as
    `np.float` and `np.int`. Mapping them to Python builtins preserves the
    historical behavior without patching vendored source files.
    """
    try:
        import numpy as np
    except Exception:
        return

    aliases = {
        "float": float,
        "int": int,
        "complex": complex,
        "bool": bool,
    }
    for name, value in aliases.items():
        if name not in np.__dict__:
            setattr(np, name, value)


def patch_torch_load_legacy_weights() -> None:
    """Restore legacy `torch.load` default for trusted bundled RVC checkpoints.

    PyTorch 2.6 changed `torch.load` to default `weights_only=True`. Older RVC
    and fairseq checkpoints (Hubert/pretrained/model weights) store objects that
    require the historical `weights_only=False` behavior. The desktop package
    ships and loads these local checkpoint files as trusted runtime assets, so we
    apply a process-wide compatibility shim unless callers explicitly pass their
    own `weights_only` value.
    """
    try:
        import torch
    except Exception:
        return

    if not hasattr(torch, "load"):
        return

    if getattr(torch.load, "_aisc_legacy_weights_patch", False):
        return

    original_load = torch.load

    def load_with_legacy_default(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    load_with_legacy_default._aisc_legacy_weights_patch = True  # type: ignore[attr-defined]
    load_with_legacy_default._aisc_original_load = original_load  # type: ignore[attr-defined]
    torch.load = load_with_legacy_default  # type: ignore[assignment]
