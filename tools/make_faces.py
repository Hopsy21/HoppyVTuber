"""Obličeje Hoppy a Coppera jako PNG (průhledné pozadí, 1024×1024) – složené ze SKUTEČNÝCH dílů modelů.

Díly (vrstvy) se vykreslí z characters/*.glb pohledem zepředu (ploché barvy):
  Hoppy:  oči, zavřená očka, nos, pusinka „w", otevřená pusa, blush   (přímo uzly Face_* z modelu)
  Copper: namalované oči, obvaz a pusa z textury hlavy (kůže se odstraní), zavřená očka, UwU očka,
          úsměv, otevřená pusa a blush (nálepky z tools/build_copper.py)
Nové výrazy (blink, hurt, cry, pain) jsou poskládané z týchž dílů (převrácené, zmáčknuté, půlky);
dokreslené jsou jen slzy, kapka potu, obočí a > < – stejnou barvou a tloušťkou čáry jako zavřená očka.

Použití:  python3 tools/make_faces.py <složka s L_*.png vrstvami> characters/faces
(vrstvy L_*.png vyrábí render obou GLB, viz README → Obličeje)
"""
import math, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops

LAY, OUT = sys.argv[1], sys.argv[2]
N = 1024
TEAR = (110, 190, 255, 235)


def L(name):
    return Image.open(os.path.join(LAY, f'L_{name}.png')).convert('RGBA')


def key_skin(im, keep_brown=False):
    """Odstraní oranžovou kůži (a oranžové krycí plošky nálepek), nechá černou, šedou a barevné kresby."""
    a = np.asarray(im).astype(np.float32)
    rgb, al = a[..., :3], a[..., 3]
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    orange = (r > 150) & (r - b > 110) & (g > 60) & (g < 190) & (sat > 0.55)
    pink = (r > 180) & (b > 80) & (r - g > 60)          # jazyk, blush – nechat
    keep = ~orange | pink
    # měkký okraj: tmavé přechody (černá→oranžová) průhledné podle jasu
    soft = np.clip((200 - mx) / 120, 0, 1)
    alpha = np.where(keep, 1.0, soft * (sat < 0.95)) * (al / 255)
    out = a.copy(); out[..., 3] = alpha * 255
    return Image.fromarray(out.astype(np.uint8), 'RGBA')


def crop_rows(im, y0, y1, x0=0, x1=N):
    m = Image.new('L', (N, N), 0); ImageDraw.Draw(m).rectangle([x0, y0, x1, y1], fill=255)
    out = im.copy(); out.putalpha(ImageChops.multiply(im.getchannel('A'), m)); return out


def flip_v(im, cy):
    """Převrátí vrstvu svisle kolem řádku cy (∩ -> ∪, úsměv -> smutek)."""
    f = im.transpose(Image.FLIP_TOP_BOTTOM)
    out = Image.new('RGBA', (N, N)); out.alpha_composite(f, (0, int(2 * cy - N)) if 2 * cy - N >= 0 else (0, 0))
    if 2 * cy - N < 0:
        out = Image.new('RGBA', (N, N)); out.paste(f.crop((0, int(N - 2 * cy), N, N)), (0, 0))
    return out


def squash_v(im, cy, k):
    """Zmáčkne vrstvu svisle kolem cy (k < 1 = užší, např. mrknutí)."""
    h = max(1, int(N * k)); s = im.resize((N, h), Image.LANCZOS)
    out = Image.new('RGBA', (N, N)); out.alpha_composite(s, (0, int(cy - cy * k))); return out


def half(im, side):
    """Levá (-1) nebo pravá (+1) půlka (z pohledu diváka)."""
    return crop_rows(im, 0, N, 0, N // 2) if side < 0 else crop_rows(im, 0, N, N // 2, N)


def ink_of(im):
    a = np.asarray(im); m = a[..., 3] > 200
    c = np.median(a[m][:, :3], 0) if m.sum() else np.array([22, 18, 20])
    return tuple(int(x) for x in c) + (255,)


def stroke_width(im):
    """Tloušťka čáry zavřených oček (pro dokreslené prvky ve stejném stylu)."""
    a = np.asarray(im)[..., 3] > 128
    cols = [a[:, x].sum() for x in range(N) if a[:, x].sum() > 0]
    return int(np.median(cols)) if cols else 14


class Draw:
    def __init__(self, ink, t): self.ink, self.t = ink, t
    def seg(self, d, a, b, t=None):
        t = t or self.t
        d.line([a, b], fill=self.ink, width=t)
        for p in (a, b): d.ellipse([p[0] - t / 2, p[1] - t / 2, p[0] + t / 2, p[1] + t / 2], fill=self.ink)
    def brow(self, d, cx, cy, side, w=90):
        # ustarané obočí: vnitřní konec výš
        self.seg(d, (cx - w / 2, cy - 14 * side), (cx + w / 2, cy + 14 * side))
    def arrow(self, d, cx, cy, side, w=70, h=55):
        # > (levé oko) / < (pravé oko)
        tip = (cx + w / 2 * (-side), cy)
        self.seg(d, (cx - w / 2 * (-side), cy - h), tip); self.seg(d, tip, (cx - w / 2 * (-side), cy + h))
    def teeth(self, d, cx, cy, w, h):
        o = max(4, int(self.t * 0.6)); thin = max(3, int(self.t * 0.35))
        d.rounded_rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], radius=h / 2.5, fill=(255, 255, 255, 255), outline=self.ink, width=o)
        d.line([(cx - w / 2 + o, cy), (cx + w / 2 - o, cy)], fill=self.ink, width=thin)
        for k in (-1, 0, 1):
            d.line([(cx + k * w / 4, cy - h / 2 + o), (cx + k * w / 4, cy + h / 2 - o)], fill=self.ink, width=thin)


def drop(d, cx, cy, r):
    d.polygon([(cx, cy - r * 1.9), (cx - r * 0.85, cy - r * 0.25), (cx + r * 0.85, cy - r * 0.25)], fill=TEAR)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=TEAR)
    d.ellipse([cx - r * 0.45, cy - r * 0.35, cx - r * 0.05, cy + r * 0.05], fill=(255, 255, 255, 190))


def tears(d, cx, cy, length, w):
    d.rounded_rectangle([cx - w / 2, cy, cx + w / 2, cy + length], radius=w / 2, fill=TEAR)
    drop(d, cx, cy + length + w * 0.6, w * 0.9)


def bbox(im):
    a = np.asarray(im)[..., 3] > 40
    ys, xs = np.where(a)
    return (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else (0, 0, N, N)


def build(name, parts, eye_y, mouth_y, eyes_x):
    """parts: dict vrstev. eye_y/mouth_y = řádky středů (px), eyes_x = x středů očí (L, R)."""
    ink = ink_of(parts['closed']); t = max(8, stroke_width(parts['closed']))
    D = Draw(ink, t)
    base = parts.get('base')                          # obvaz u Coppera, nos u Hoppy
    def comp(*layers):
        im = Image.new('RGBA', (N, N))
        for l in layers:
            if l is not None: im.alpha_composite(l)
        return im
    ex = {}
    ex['neutral'] = comp(parts['eyes'], parts['smile'], base)
    ex['blink'] = comp(squash_v(parts['closed'], eye_y, 0.35), parts['smile'], base)
    ex['happy'] = comp(parts['closed'], parts['open'], parts['blush'], base)
    ex['talk'] = comp(parts['eyes'], parts['open'], base)
    ex['uwu'] = comp(parts['uwu'], parts['smile'], parts['blush'], base)

    # hurt: jedno oko zavřené, druhé přimhouřené, smutná pusinka (převrácený úsměv), obočí, kapka potu
    im = comp(half(parts['closed'], -1), squash_v(half(parts['eyes'], 1), eye_y, 0.8),
              flip_v(parts['smile'], mouth_y), parts['blush'], base)
    d = ImageDraw.Draw(im); eb = bbox(parts['eyes'])
    for cx, side in ((eyes_x[0], -1), (eyes_x[1], 1)): D.brow(d, cx, eb[1] - 2.2 * t, side)
    drop(d, eb[2] + 3 * t, eb[1] + t, 2.2 * t)
    ex['hurt'] = im

    # cry: zavřená očka, proudy slz, smutná otevřená pusa (převrácená), obočí
    im = comp(parts['closed'], flip_v(parts['open'], mouth_y), parts['blush'])
    d = ImageDraw.Draw(im); cb = bbox(parts['closed'])
    for cx, side in ((eyes_x[0], -1), (eyes_x[1], 1)):
        D.brow(d, cx, cb[1] - 3.2 * t, side)
        tears(d, cx + side * 0.25 * (cb[2] - cb[0]) / 2, cb[3] + 0.5 * t, (mouth_y - cb[3]) * 0.9, 2.4 * t)
    if base is not None: im.alpha_composite(base)
    ex['cry'] = im

    # pain: > < očka, zaťaté zuby, kapky potu
    im = comp(base)
    d = ImageDraw.Draw(im)
    for cx, side in ((eyes_x[0], -1), (eyes_x[1], 1)): D.arrow(d, cx, eye_y, side, w=5.5 * t, h=3.6 * t)
    ob = bbox(parts['open']); mw = max((ob[2] - ob[0]) * 0.95, 9 * t)
    D.teeth(d, (ob[0] + ob[2]) / 2, mouth_y, mw, max(mw * 0.36, 4 * t))
    drop(d, eyes_x[0] - 6.5 * t, eye_y - 4 * t, 2.2 * t); drop(d, eyes_x[1] + 6.5 * t, eye_y - 2.5 * t, 2.2 * t)
    if base is not None: im.alpha_composite(base)
    ex['pain'] = im

    od = os.path.join(OUT, name); os.makedirs(od, exist_ok=True)
    for k, im in ex.items(): im.save(os.path.join(od, f'{name}_{k}.png'))
    parts['blush'].save(os.path.join(od, f'{name}_blush_layer.png'))
    return ex


# ------------------------------------------------------------------ Hoppy (díly přímo z modelu)
hp = dict(eyes=L('hoppy_eyes'), closed=L('hoppy_eyes_closed'), smile=L('hoppy_mouth_closed'),
          open=L('hoppy_mouth_open'), blush=L('hoppy_blush'), base=L('hoppy_nose'))
hp['uwu'] = flip_v(hp['closed'], (bbox(hp['closed'])[1] + bbox(hp['closed'])[3]) / 2)
eb = bbox(hp['eyes']); mb = bbox(hp['smile'])
build('Hoppy_Hopsy21', hp, (eb[1] + eb[3]) / 2, (mb[1] + mb[3]) / 2,
      (eb[0] + (eb[2] - eb[0]) * 0.22, eb[0] + (eb[2] - eb[0]) * 0.78))

# ------------------------------------------------------------------ Copper (textura + nálepky, bez kůže)
head = key_skin(L('copper_head'))
# rozdělení namalovaného obličeje: oči (černé), obvaz (šedý uprostřed); původní smutná pusa se nepoužije
a = np.asarray(head).astype(np.float32)
dark = (a[..., :3].max(-1) < 70) & (a[..., 3] > 30)
gray = (a[..., :3].max(-1) >= 70) & (a[..., :3].max(-1) - a[..., :3].min(-1) < 40) & (a[..., 3] > 30)
ys, xs = np.where(dark)
eye_rows = ys < np.percentile(ys, 92)
mid_x = N / 2                                       # hlava je vycentrovaná (x = 0)
def mask_layer(m):
    """Vrstva z masky s vyhlazeným okrajem (textura modelu má zubaté hrany)."""
    out = np.asarray(head).copy()
    al = Image.fromarray(np.where(m, out[..., 3], 0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.2))
    al = al.point(lambda v: max(0, min(255, int((v - 70) * 255 / 120))))
    src = Image.fromarray(np.where(m[..., None], out[..., :3], 0).astype(np.uint8))
    light = out[..., :3][m].mean() > 100            # obvaz (světlý) vs. oči (černé)
    rgb = src.filter(ImageFilter.MaxFilter(7)) if light else Image.new('RGB', src.size, (0, 0, 0))
    return Image.merge('RGBA', (*rgb.split(), al))
yy, xx = np.mgrid[0:N, 0:N]
eye_top, eye_bot = ys[eye_rows].min(), ys[eye_rows].max()
# oči jsou ±0,10 od středu (±205 px), půl šířky ~60 px; obvaz je široký ~±100 px
eyes_m = dark & (yy <= eye_bot + 6) & (np.abs(xx - mid_x) > 125)
band_m = (gray & (np.abs(xx - mid_x) <= 125) | dark & (np.abs(xx - mid_x) <= 90)) & (yy >= eye_top - 10) & (yy <= eye_bot + 10)
cp = dict(eyes=mask_layer(eyes_m), base=mask_layer(band_m),
          closed=key_skin(L('copper_eyes_closed')), uwu=key_skin(L('copper_eyes_uwu')),
          smile=key_skin(L('copper_mouth_closed')), open=key_skin(L('copper_mouth_open')),
          blush=L('copper_blush'))
eb = bbox(cp['eyes']); mb = bbox(cp['smile'])
lx = xx[eyes_m & (xx < mid_x)].mean(); rx = xx[eyes_m & (xx > mid_x)].mean()
build('Silly_Copper', cp, (eb[1] + eb[3]) / 2, (mb[1] + mb[3]) / 2, (lx, rx))
print('hotovo ->', OUT)
