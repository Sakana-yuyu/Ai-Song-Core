"""
Audio merge utility: mix converted vocals with instrumental track.
"""

import os

from rvc_config import configure_pydub_ffmpeg


def merge_audio(
    instrumental_path: str,
    vocals_path: str,
    output_path: str,
    vocal_volume: float = 1.0,
    instrumental_volume: float = 1.0,
    output_format: str = "wav",
) -> str:
    """
    Mix instrumental and vocals into a single output file.
    Volume params are linear multipliers (1.0 = original, 2.0 = +6dB).
    Returns the output_path on success.
    """
    configure_pydub_ffmpeg()
    from pydub import AudioSegment

    instrumental = AudioSegment.from_file(instrumental_path)
    vocals = AudioSegment.from_file(vocals_path)

    if vocal_volume != 1.0:
        import math
        db_change = 20 * math.log10(max(vocal_volume, 1e-6))
        vocals = vocals + db_change

    if instrumental_volume != 1.0:
        import math
        db_change = 20 * math.log10(max(instrumental_volume, 1e-6))
        instrumental = instrumental + db_change

    # Pad shorter track with silence so overlay works correctly
    if len(vocals) < len(instrumental):
        vocals = vocals + AudioSegment.silent(duration=len(instrumental) - len(vocals))
    elif len(instrumental) < len(vocals):
        instrumental = instrumental + AudioSegment.silent(duration=len(vocals) - len(instrumental))

    mixed = instrumental.overlay(vocals)

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fmt = output_format.lower().lstrip(".")
    mixed.export(output_path, format=fmt)
    return output_path
