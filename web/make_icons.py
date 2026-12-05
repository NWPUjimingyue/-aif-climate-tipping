"""Draws the explorer's icon, a miniature of the universal phase diagram: learning (red) above the
boundary K_a, the ignorance attractor (blue) below it, and one agent (white ring) inside the attractor.
Writes docs/icons/*.png for the web app and desktop/icon.ico, desktop/icon.png for the Windows program.

usage: python3 web/make_icons.py   (needs Pillow)"""
import math
import pathlib

from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parent.parent
RED, BLUE, INK, WHITE = (178, 24, 43), (33, 102, 172), (16, 26, 38), (255, 255, 255)


def art(S=2048, rounded=True):
    img = Image.new('RGB', (S, S), BLUE)
    d = ImageDraw.Draw(img)
    # boundary: a falling curve like K_a(p_c), from upper left to lower right
    curve = [(x, S * (0.30 + 0.38 * (x / S) - 0.10 * (x / S) ** 2 + 0.06 * math.sin(math.pi * x / S))) for x in range(0, S + 1, 8)]
    d.polygon([(0, 0)] + curve + [(S, 0)], fill=RED)
    hw = 0.019 * S   # boundary as a filled band, smooth after downsampling
    d.polygon([(x, y - hw) for x, y in curve] + [(x, y + hw) for x, y in curve[::-1]], fill=INK)
    cx, cy, r, w = 0.38 * S, 0.70 * S, 0.105 * S, 0.042 * S
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=WHITE, width=int(w))
    if rounded:
        mask = Image.new('L', (S, S), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(0.2 * S), fill=255)
        out = Image.new('RGBA', (S, S), (0, 0, 0, 0)); out.paste(img, (0, 0), mask)
        return out
    return img.convert('RGBA')


def main():
    icons = ROOT / 'docs' / 'icons'; icons.mkdir(parents=True, exist_ok=True)
    desk = ROOT / 'desktop'; desk.mkdir(exist_ok=True)
    a, m = art(), art(rounded=False)
    for n in (32, 180, 192, 512):
        a.resize((n, n), Image.LANCZOS).save(icons / f'icon-{n}.png', optimize=True)
    m.resize((512, 512), Image.LANCZOS).save(icons / 'icon-maskable-512.png', optimize=True)
    a.resize((512, 512), Image.LANCZOS).save(desk / 'icon.png', optimize=True)
    a.resize((256, 256), Image.LANCZOS).save(desk / 'icon.ico', sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print('icons written')


if __name__ == '__main__':
    main()
