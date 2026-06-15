# coding: utf-8
"""Runtime compatibility patches for bundled legacy audio dependencies."""


def patch_numpy_legacy_aliases() -> None:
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
