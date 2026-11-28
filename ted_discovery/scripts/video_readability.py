"""Worst-case text contrast over every video: 12 frames per clip, scrim composited analytically.
Usage: python video_readability.py <static/video dir>. Needs ffmpeg + Pillow + numpy."""
import subprocess, sys, glob, os, tempfile
import numpy as np
from PIL import Image

D = sys.argv[1]
SCRIM = {"dark": 0.50, "light": 0.70}   # LOWEST alpha of the header scrim gradient (app CSS) = worst case
TEXT = (249, 246, 254)                   # #f9f6fe header text
BG = (4, 1, 9)                           # #040109 scrim colour
def lum(c):
    c = np.asarray(c, float) / 255
    c = np.where(c <= .03928, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
tl = lum(TEXT)
worst_all = 99
for f in sorted(glob.glob(os.path.join(D, "*.mp4"))):
    name = os.path.basename(f)[:-4]
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f]))
    info = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,bit_rate,codec_name", "-of", "csv=p=0", f]).decode().strip()
    tone = "dark" if name in ("doorway", "lotus", "atrium") else "light"
    a = SCRIM[tone]
    region = None
    if name == "doorway":
        # home hero: copy sits bottom-left under a radial scrim (alpha 0.62 at the corner), so measure that region only
        a, region = 0.62, (0.0, 0.45, 0.55, 1.0)   # x0,y0,x1,y1 fractions
    worst = 99
    with tempfile.TemporaryDirectory() as td:
        for i in range(12):
            t = dur * (i + .5) / 12
            out = f"{td}/{i}.png"
            subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", f, "-frames:v", "1", "-vf", "scale=320:-1", out], check=True)
            im = np.asarray(Image.open(out).convert("RGB"), float)
            if region:
                h, w = im.shape[:2]
                im = im[int(h * region[1]):int(h * region[3]), int(w * region[0]):int(w * region[2])]
            comp = im * (1 - a) + np.array(BG) * a
            L = lum(comp).ravel()
            p95 = np.percentile(L, 95)           # brightest 5% of pixels = realistic worst spot behind a word
            r = (tl + .05) / (p95 + .05)
            worst = min(worst, r)
    worst_all = min(worst_all, worst)
    print(f"{name:8s} {info:28s} dur {dur:5.1f}s  scrim {a:.2f}{" bottom-left only" if region else ""}  worst contrast (12 frames, p95 pixel) {worst:5.2f}:1  {'OK' if worst >= 4.5 else 'BELOW 4.5'}")
print(f"lowest across all clips: {worst_all:.2f}:1")
