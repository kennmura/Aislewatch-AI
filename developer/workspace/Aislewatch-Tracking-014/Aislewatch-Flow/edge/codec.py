"""Select the local video processor. No binary is downloaded by the server."""
import os
import shutil
from pathlib import Path

def ffmpeg():
    system = shutil.which('ffmpeg')
    if system:
        return system
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        executable = get_ffmpeg_exe()
        if Path(executable).is_file():
            return str(Path(executable).resolve())
    except (ImportError, RuntimeError, OSError):
        pass
    raise FileNotFoundError('Install FFmpeg with RTSP and libx264 support, then restart Aislewatch.')
