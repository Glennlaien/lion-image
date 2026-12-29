"""Fridge-magnet die-cut: art on a fixed-width AI-drawn nameplate with the number filled in + CutContour path -> PDF.

Every piece has the same width (plate width + 2*offset). The character is scaled to fit
inside plate-w x art-h, centred above the plate; the plate overlaps the feet slightly.

usage: .venv/bin/python scripts/diecut.py <image.png> <number> <out.pdf>
       [--plate-img plates/final.png] [--font fonts/Rubik.ttf] [--num-color gold] [--art-w-mm 56] [--plate-w-mm 50]
       [--art-h-mm 54] [--overlap-mm 8] [--offset-mm 3] [--radius-mm 2] [--bleed-mm 1]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.colors import CMYKColorSep, white
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

if __package__:
    from .print_compensate import DEFAULT_PRESET, PRESETS, compensate
else:
    from print_compensate import DEFAULT_PRESET, PRESETS, compensate

ROOT = Path(__file__).resolve().parents[1]

CUT = CMYKColorSep(0, 1, 0, 0, spotName="CutContour", density=1)


def art_mask(rgb: np.ndarray) -> np.ndarray:
    """Foreground = everything not reachable from the border through near-white pixels; holes filled."""
    h, w = rgb.shape[:2]
    flood = (rgb.min(axis=2) > 235).astype(np.uint8)
    ff = np.zeros((h + 2, w + 2), np.uint8)
    for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if flood[y, x] == 1:
            cv2.floodFill(flood, ff, (x, y), 2)
    fg = (flood != 2).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    keep = np.zeros_like(fg)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 0.0005 * h * w:  # drop specks, keep confetti/drops
            keep[lab == i] = 1
    cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(keep)
    cv2.drawContours(filled, cnts, -1, 1, cv2.FILLED)
    return filled


def outline_px(rgb: np.ndarray, mask: np.ndarray) -> float:
    """Typical thickness of the character's black outline (px)."""
    dark = ((rgb.max(axis=2) < 70) & (mask > 0)).astype(np.uint8)
    d = cv2.distanceTransform(dark, cv2.DIST_L2, 3)
    ridge = d[(d > 0) & (d == cv2.dilate(d, np.ones((3, 3), np.uint8)))]
    return float(2 * np.median(ridge)) if ridge.size else 8.0


def disk(r: float) -> np.ndarray:
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


GRID = 20  # px per mm for cut-line geometry


def load_plate(path: str):
    """AI-drawn blank plate -> (rgb, mask, field box (x0, y0, x1, y1), field is dark).
    The field is the flat region connected to the plate centre with the centre's colour."""
    rgb = np.array(Image.open(path).convert("RGB"))
    m = art_mask(rgb)
    ys, xs = np.nonzero(m)
    rgb, m = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1], m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    cy, cx = h // 2, w // 2
    centre = np.median(rgb[cy - 5:cy + 6, cx - 5:cx + 6].reshape(-1, 3), axis=0)
    sim = (np.abs(rgb.astype(int) - centre).max(axis=2) < 45).astype(np.uint8)
    _, lab = cv2.connectedComponents(sim)
    field = lab == lab[cy, cx]
    row, col = field[cy], field[:, cx]
    x0 = cx - np.argmin(row[cx::-1]) + 1
    x1 = cx + np.argmin(row[cx:]) - 1
    y0 = cy - np.argmin(col[cy::-1]) + 1
    y1 = cy + np.argmin(col[cy:]) - 1
    dark = float(np.dot(centre, (0.299, 0.587, 0.114))) < 150
    return rgb, m, (x0, y0, x1, y1), dark


def fit_font(path: str, txt: str, max_w: float, cap_h: float) -> ImageFont.FreeTypeFont:
    def make(size):
        f = ImageFont.truetype(path, size)
        try:
            names = [n.decode() for n in f.get_variation_names()]
            f.set_variation_by_name("ExtraBold" if "ExtraBold" in names else "Bold")
        except OSError:
            pass  # static font
        return f
    size = 8
    while True:
        f = make(size + 2)
        _, t, _, b = f.getbbox("0")
        if b - t > cap_h or f.getlength(txt) > max_w:
            return make(size)
        size += 2


NUM_COLORS = {"red": (178, 18, 30, 255), "ink": (40, 26, 20, 255), "white": (255, 255, 255, 255),
              "black": (20, 14, 12, 255), "gold": (255, 214, 90, 255)}


def plate_with_number(plate_rgb, plate_mask, box, dark, number: int, font_path: str,
                      num_color: str = "auto") -> Image.Image:
    """Flat, high-contrast digits centred in the plate's empty field; no outline, gloss or shadow.
    auto: white on a dark field, deep red on a light field."""
    im = Image.fromarray(np.dstack([plate_rgb, cv2.dilate(plate_mask, disk(2)) * 255]).astype(np.uint8))
    g = ImageDraw.Draw(im)
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    txt = f"{number:03d}"
    font = fit_font(font_path, txt, 0.70 * bw, 0.62 * bh)
    color = NUM_COLORS[("white" if dark else "red") if num_color == "auto" else num_color]
    l, t, r, b = g.textbbox((0, 0), txt, font=font)
    g.text((x0 + (bw - (r - l)) / 2 - l, y0 + (bh - (b - t)) / 2 - t), txt, font=font, fill=color)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("number", type=int)
    ap.add_argument("out")
    ap.add_argument("--plate-img", default=str(ROOT / "plates/final.png"))
    ap.add_argument("--font", default=str(ROOT / "fonts/Rubik.ttf"))
    ap.add_argument("--preset", choices=[*PRESETS, "none"], default=DEFAULT_PRESET)
    ap.add_argument("--num-color", choices=["auto", *NUM_COLORS], default="gold")
    ap.add_argument("--art-w-mm", type=float, default=56)
    ap.add_argument("--plate-w-mm", type=float, default=50)
    ap.add_argument("--art-h-mm", type=float, default=54)
    ap.add_argument("--overlap-mm", type=float, default=8)
    ap.add_argument("--offset-mm", type=float, default=3)
    ap.add_argument("--radius-mm", type=float, default=2)
    ap.add_argument("--bleed-mm", type=float, default=1)
    a = ap.parse_args()

    rgb = np.array(Image.open(a.image).convert("RGB"))
    mask = art_mask(rgb)
    if not mask.any() or mask[0, 0] or mask[-1, -1]:
        ap.error("expected a nonempty illustration with a white margin")
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rgb, mask = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    ah, aw = mask.shape
    s = min(a.art_w_mm / aw, a.art_h_mm / ah)  # mm per art px
    stroke_mm = outline_px(rgb, mask) * s
    p_rgb, p_mask, p_box, p_dark = load_plate(a.plate_img)
    plate_h_mm = a.plate_w_mm * p_mask.shape[0] / p_mask.shape[1]

    M = a.offset_mm + 3 * a.radius_mm + a.bleed_mm + 2  # page margin around everything, mm
    art_w, art_h = aw * s, ah * s
    box_w = max(a.art_w_mm, a.plate_w_mm)
    art_x, art_y = M + (box_w - art_w) / 2, M
    plate_x, plate_y = M + (box_w - a.plate_w_mm) / 2, M + art_h - a.overlap_mm
    Wmm, Hmm = box_w + 2 * M, plate_y + plate_h_mm + M

    # cut geometry on a GRID px/mm raster
    grid = np.zeros((int(np.ceil(Hmm * GRID)), int(np.ceil(Wmm * GRID))), np.uint8)
    gm = cv2.resize(mask, (int(round(art_w * GRID)), int(round(art_h * GRID))), interpolation=cv2.INTER_NEAREST)
    gx, gy = int(round(art_x * GRID)), int(round(art_y * GRID))
    grid[gy:gy + gm.shape[0], gx:gx + gm.shape[1]] |= gm
    px0, py0 = int(round(plate_x * GRID)), int(round(plate_y * GRID))
    pm = cv2.resize(p_mask, (int(round(a.plate_w_mm * GRID)), int(round(plate_h_mm * GRID))),
                    interpolation=cv2.INTER_NEAREST)
    grid[py0:py0 + pm.shape[0], px0:px0 + pm.shape[1]] |= pm

    off, rad, bleed = (v * GRID for v in (a.offset_mm, a.radius_mm, a.bleed_mm))
    cut = cv2.dilate(grid, disk(off + rad))
    cut = cv2.erode(cut, disk(rad))
    close_r = rad * 2
    cut = cv2.morphologyEx(cut, cv2.MORPH_CLOSE, disk(close_r))
    while len(cv2.findContours(cut, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]) > 1:
        close_r *= 1.5  # bridge floating pieces (drops, confetti) into one piece
        if close_r > M * GRID:
            ap.error("detached artwork: move distant elements closer before cutting")
        cut = cv2.morphologyEx(cut, cv2.MORPH_CLOSE, disk(close_r))
    c = cv2.findContours(cut, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0][:, 0, :].astype(np.float64)
    k = 7
    c = np.stack([np.convolve(np.r_[c[-k:, i], c[:, i], c[:k, i]], np.ones(2 * k + 1) / (2 * k + 1), "valid")
                  for i in range(2)], 1)
    c = cv2.approxPolyDP(c.astype(np.float32).reshape(-1, 1, 2), 0.6, True)[:, 0, :]
    under = cv2.dilate(cut, disk(bleed))
    ucnt = cv2.findContours(under, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0][:, 0, :]

    def P(x, y):  # grid px -> pdf points
        return x / GRID * mm, (Hmm - y / GRID) * mm

    pdf = canvas.Canvas(a.out, pagesize=(Wmm * mm, Hmm * mm))
    pdf.setTitle(f"magnet #{a.number}")

    def path(pts):
        p = pdf.beginPath()
        p.moveTo(*P(*pts[0]))
        for q in pts[1:]:
            p.lineTo(*P(*q))
        p.close()
        return p

    pdf.setFillColor(white)
    pdf.drawPath(path(ucnt), stroke=0, fill=1)

    # Keep geometry and the spot color independent of print compensation.
    def printable(layer):
        if a.preset != "none":
            rgb = compensate(np.asarray(layer)[:, :, :3], PRESETS[a.preset])
            adjusted = Image.fromarray(rgb)
            adjusted.putalpha(layer.getchannel("A"))
            layer = adjusted
        return ImageReader(layer)

    art = Image.fromarray(rgb)
    art.putalpha(Image.fromarray(cv2.dilate(mask, disk(2)) * 255))
    pdf.drawImage(printable(art), art_x * mm, (Hmm - art_y - art_h) * mm, art_w * mm, art_h * mm, mask="auto")
    plate = plate_with_number(p_rgb, p_mask, p_box, p_dark, a.number, a.font, a.num_color)
    pdf.drawImage(printable(plate), plate_x * mm, (Hmm - plate_y - plate_h_mm) * mm,
                  a.plate_w_mm * mm, plate_h_mm * mm, mask="auto")

    pdf.setStrokeColor(CUT)
    pdf.setLineWidth(0.25)
    pdf.drawPath(path(c), stroke=1, fill=0)
    pdf.showPage()
    pdf.save()
    cys, cxs = np.nonzero(cut)
    print(f"ok {a.out}: piece {(cxs.max() - cxs.min()) / GRID:.1f}x{(cys.max() - cys.min()) / GRID:.1f} mm, "
          f"outline {stroke_mm:.2f} mm, cut {len(c)} nodes")


if __name__ == "__main__":
    main()
