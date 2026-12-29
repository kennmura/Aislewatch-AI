"""Regenerate our abstract shelf fixture with FFmpeg's color and drawbox filters."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def generate(dest: Path, active: bool = True):
    # This hand-authored signal fixture exercises the video path without any
    # customers, footage rights, external downloads, fonts, or live credentials.
    elements = []

    def box(x, y, w, h, color, when=None):
        part = f"drawbox=x={x}:y={y}:w={w}:h={h}:color=0x{color}:t=fill"
        if when:
            part += f":enable='{when}'"
        elements.append(part)

    box(0, 0, 640, 18, "223742")
    box(0, 342, 640, 18, "223742")
    for x in (10, 316, 622):
        box(x, 18, 8, 324, "293d4b")
    palette = (("2f938b", "87d8b4"), ("ce8044", "f0c471"),
               ("476f9f", "bcd4ee"), ("bd5360", "ef9fa5"))
    for row in range(3):
        y = 18 + row*108
        box(18, y, 604, 10, "182532")
        box(12, y+96, 616, 6, "a3b2bb")
        box(12, y+102, 616, 6, "445868")
        for col in range(12):
            x = 24+48*col+(18 if col >= 6 else 0)
            color, stripe = palette[(row+col//3)%4]
            when = None
            if row == 1 and col in (3, 4, 5, 6, 7, 8) and active:
                when = f"lt(t,{3.0+(col-3)*0.23:.2f})"
            box(x-2, y+90, 44, 6, "111f2c")
            box(x, y+21, 40, 73, color, when)
            box(x, y+20, 40, 7, stripe, when)
            box(x, y+39, 40, 31, "f6ecd8", when)
            box(x+4, y+44, 32, 7, color, when)
            box(x+9, y+54, 22, 3, "839594", when)
            box(x+11, y+60, 18, 3, "839594", when)
            box(x+35, y+21, 5, 73, "132433@0.26", when)
            box(x, y+96, 24, 6, "ffeebd")
    if active:
        # A simplified gripper traverses the middle row.
        for step in range(12):
            x = 144 + 24*step + (18 if step >= 6 else 0)
            window = f"between(t,{2.82+step*.115:.3f},{2.82+(step+1)*.115:.3f})"
            box(x, 166, 68, 32, "384a52", window)
            box(x+10, 171, 48, 22, "e7c28e", window)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "lavfi",
                    "-i", "color=0x213443:size=640x360:rate=15:duration=8",
                    "-filter_threads", "1", "-vf", ",".join(elements), "-an",
                    "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(dest)], check=True)


if __name__ == "__main__":
    generate(ROOT / "samples" / "shelf-test.mp4")
