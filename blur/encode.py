"""Re-encode pipeline output to H.264 so browsers (and the web UI) can play it.

OpenCV's VideoWriter emits MPEG-4 Part 2 ('mp4v'), which <video> tags won't
play. Uses system ffmpeg if present, else the binary bundled with
imageio-ffmpeg. No-op (with a warning) if neither is available.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def reencode_h264(path: str | Path) -> bool:
    """Re-encode a video in place to H.264 + faststart. Returns True on success."""
    path = Path(path)
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        print(f"warning: ffmpeg not found; {path.name} may not play in browsers")
        return False
    tmp = path.with_name(path.stem + ".h264tmp.mp4")
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-i", str(path),
                "-c:v", "libx264", "-preset", "fast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                str(tmp),
            ],
            check=True,
            capture_output=True,
        )
        tmp.replace(path)
        return True
    except subprocess.CalledProcessError as e:
        tmp.unlink(missing_ok=True)
        print(f"warning: H.264 re-encode failed: {e.stderr.decode(errors='replace')[:300]}")
        return False
