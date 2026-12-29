"""Compose die-cut magnet PDFs into a 3x3 preview grid (PNG).

usage: .venv/bin/python scripts/grid.py <out.png> <piece1.pdf> ... <piece9.pdf>
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

out, pdfs = sys.argv[1], sys.argv[2:]
assert len(pdfs) == 9, "need exactly 9 PDFs"
gap, bg = 30, (238, 238, 238)
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(["qlmanage", "-t", "-s", "1000", "-o", tmp, *pdfs], check=True, capture_output=True)
    ims = [Image.open(Path(tmp) / (Path(p).name + ".png")).convert("RGB") for p in pdfs]
    w, h = ims[0].size  # all pieces share one page size
    sheet = Image.new("RGB", (3 * w + 4 * gap, 3 * h + 4 * gap), bg)
    for i, im in enumerate(ims):
        sheet.paste(im.resize((w, h)), (gap + (i % 3) * (w + gap), gap + (i // 3) * (h + gap)))
    sheet.save(out)
print("ok", out, sheet.size)
