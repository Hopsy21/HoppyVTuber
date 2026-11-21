"""Postaví Coppera pro aplikaci: z jedné statické sochy (Sketchfab, 11 kusů) udělá postavu se stejnou
kostrou a funkcemi jako Hoppy.

  - velikost a poloha jako Hoppy (chodidla y=0, špičky uší y=1.4806, střed x=0, dopředu +Z)
  - kosti se stejnými jmény jako Hoppy (Head, LeftEar, Tail, ...) -> sledování hlavy, pružné uši a ocásek
  - Hoppyiny animace (Idle, Talk, Wave, Happy, Blink) přenesené na Copperovy kosti
  - obličej: „nálepky" přesně na povrchu hlavy (úsměv místo smutné pusy, otevřená pusa,
    zavřená očka, blush) se stejnými jmény uzlů jako u Hoppy (Face_*), takže fungují mluvení,
    mrkání, radost, UwU i efekty

Použití:
  python3 tools/convert_specgloss.py copper_downloadable_version.glb copper_mr.glb
  python3 tools/build_copper.py copper_mr.glb app/src/main/assets/models/hoppy.glb app/src/main/assets/models/copper.glb

Model: „Copper (downloadable version)" od 457R4L_xX, licence CC-BY-4.0 (viz README).
"""
import io, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.path.dirname(__file__))
from glbio import Glb, Writer

SRC, HOPPY, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
RAW_H = 1.4806            # výška Hoppy v souboru – Copper dostane stejnou
g = Glb(SRC)
Wm = g.node_world()

# ---------------------------------------------------------------- 1) kusy modelu ve „Hoppy" souřadnicích
NAME = {  # Sketchfab uzel -> kost, ke které kus patří
    'Object_5': 'UpperTorso', 'Object_7': 'LeftUpperArm', 'Object_9': 'RightUpperArm',
    'Object_11': 'RightUpperLeg', 'Object_13': 'LeftUpperLeg', 'Object_15': 'Tail',
    'Object_18': 'Head', 'Object_20': 'RightEar', 'Object_22': 'LeftEar',
    'Object_24': 'RightCheekFluff', 'Object_26': 'LeftCheekFluff',
}
raw = {}
for i, n in enumerate(g.j['nodes']):
    if 'mesh' not in n: continue
    prim = g.j['meshes'][n['mesh']]['primitives'][0]
    pos = g.acc(prim['attributes']['POSITION']).astype(float)
    nor = g.acc(prim['attributes']['NORMAL']).astype(float)
    uv = g.acc(prim['attributes']['TEXCOORD_0']).astype(float)
    idx = g.acc(prim['indices']).reshape(-1).astype(np.int64)
    M = Wm[i]
    pw = (M @ np.c_[pos, np.ones(len(pos))].T).T[:, :3]
    nw = (np.linalg.inv(M[:3, :3]).T @ nor.T).T
    nw /= np.linalg.norm(nw, axis=1, keepdims=True) + 1e-12
    raw[n['name']] = dict(p=pw, n=nw, uv=uv, idx=idx, mat=prim['material'])

allp = np.concatenate([v['p'] for v in raw.values()])
lo, hi = allp.min(0), allp.max(0)
S = RAW_H / (hi[1] - lo[1])
body = raw['Object_5']['p']
O = np.array([(body[:, 0].min() + body[:, 0].max()) / 2, lo[1], (body[:, 2].min() + body[:, 2].max()) / 2])
for v in raw.values(): v['p'] = (v['p'] - O) * S

# ---------------------------------------------------------------- 2) kostra (jména jako Hoppy)
BONES = {  # jméno: (rodič, světová poloha kloubu)
    'Root': (None, (0, 0, 0)),
    'LowerTorso': ('Root', (0, 0.40, 0)),
    'UpperTorso': ('LowerTorso', (0, 0.46, 0)),
    'Head': ('UpperTorso', (0, 0.809, 0)),
    'LeftEar': ('Head', (0.16, 1.02, -0.03)),
    'RightEar': ('Head', (-0.16, 1.02, 0.0)),
    'LeftCheekFluff': ('Head', (0.14, 0.80, 0.0)),
    'RightCheekFluff': ('Head', (-0.14, 0.80, 0.03)),
    'LeftUpperArm': ('UpperTorso', (0.12, 0.66, -0.01)),
    'RightUpperArm': ('UpperTorso', (-0.12, 0.66, -0.01)),
    'LeftUpperLeg': ('LowerTorso', (0.115, 0.36, 0)),
    'RightUpperLeg': ('LowerTorso', (-0.115, 0.36, 0)),
    'Tail': ('LowerTorso', (-0.02, 0.42, -0.06)),
}
BW = {k: np.array(v[1], float) for k, v in BONES.items()}

w = Writer()
w.j['asset']['extras'] = {'title': 'Copper (downloadable version)', 'author': '457R4L_xX (https://sketchfab.com/457R4L_xX)',
                          'license': 'CC-BY-4.0', 'source': 'https://sketchfab.com/3d-models/copper-downloadable-version-2d53af00f35640b9969c82801b62f5b1',
                          'note': 'rigged + face decals for Hoppy VTuber by tools/build_copper.py'}
nodes = w.j['nodes']
nodes.append({'name': 'Copper', 'children': []})            # 0 = kořen scény
bone_idx = {}
for name, (par, _) in BONES.items():
    t = BW[name] - (BW[par] if par else 0)
    nodes.append({'name': name, 'translation': [float(x) for x in t], 'children': []})
    bone_idx[name] = len(nodes) - 1
    if par: nodes[bone_idx[par]]['children'].append(bone_idx[name])
    else: nodes[0]['children'].append(bone_idx[name])

# ---------------------------------------------------------------- 3) materiály a textury (jen barva)
tex_map = {}
def texture_of(src_mat):
    m = g.j['materials'][src_mat]
    t = m.get('pbrMetallicRoughness', {}).get('baseColorTexture')
    if t is None: return None, m.get('pbrMetallicRoughness', {}).get('baseColorFactor', [1, 1, 1, 1])
    si = g.j['textures'][t['index']]['source']
    if si not in tex_map:
        tex_map[si] = w.image(bytes(g.image_bytes(si)), 'copper_%d' % si)
    return tex_map[si], None
mat_map = {}
def material(src_mat):
    if src_mat in mat_map: return mat_map[src_mat]
    m = g.j['materials'][src_mat]
    ti, col = texture_of(src_mat)
    pbr = {'metallicFactor': 0.0, 'roughnessFactor': 0.6}
    if ti is not None: pbr['baseColorTexture'] = {'index': ti}
    if col is not None: pbr['baseColorFactor'] = col
    w.j['materials'].append({'name': 'Copper_' + m.get('name', str(src_mat)), 'pbrMetallicRoughness': pbr, 'doubleSided': True})
    mat_map[src_mat] = len(w.j['materials']) - 1
    return mat_map[src_mat]

def add_mesh(name, bone, p, n, uv, idx, mat, translation=None):
    """Mesh jako dítě kosti; vrcholy relativně ke kloubu (nebo k `translation`)."""
    base = BW[bone] + (np.zeros(3) if translation is None else translation)
    used = np.unique(idx)
    remap = -np.ones(len(p), np.int64); remap[used] = np.arange(len(used))
    P = (p[used] - base).astype(np.float32); N = n[used].astype(np.float32); U = uv[used].astype(np.float32)
    I = remap[idx]
    I = I.astype(np.uint16 if len(used) < 65535 else np.uint32)
    prim = {'attributes': {'POSITION': w.accessor(P, 34962, minmax=True), 'NORMAL': w.accessor(N, 34962),
                           'TEXCOORD_0': w.accessor(U, 34962)},
            'indices': w.accessor(I, 34963), 'material': mat}
    w.j['meshes'].append({'name': name, 'primitives': [prim]})
    node = {'name': name, 'mesh': len(w.j['meshes']) - 1}
    if translation is not None: node['translation'] = [float(x) for x in translation]
    nodes.append(node)
    nodes[bone_idx[bone]]['children'].append(len(nodes) - 1)

for src, bone in NAME.items():
    v = raw[src]
    add_mesh('Mesh_' + bone, bone, v['p'], v['n'], v['uv'], v['idx'], material(v['mat']))

# ---------------------------------------------------------------- 4) obličej: nálepky na povrchu hlavy
head = raw['Object_18']
hp, hn, tri = head['p'], head['n'], head['idx'].reshape(-1, 3)
ti, _ = texture_of(head['mat'])
img = Image.open(io.BytesIO(bytes(g.image_bytes(g.j['textures'][g.j['materials'][head['mat']]['pbrMetallicRoughness']['baseColorTexture']['index']]['source'])))).convert('RGB')
# barva kůže přímo kolem očí a pusy (změřená z textury hlavy, bez tmavých kreseb)
_uv = head['uv']; _a = np.asarray(img).astype(float); _H, _W = _a.shape[:2]
_c = _a[np.clip((_uv[:, 1] % 1) * _H, 0, _H - 1).astype(int), np.clip((_uv[:, 0] % 1) * _W, 0, _W - 1).astype(int)]
_m = (abs(hp[:, 0]) < 0.22) & (hp[:, 1] > 0.74) & (hp[:, 1] < 1.06) & (hp[:, 2] > 0.1) & (_c.sum(1) > 330) & (_c[:, 0] - _c[:, 2] > 120)
SKIN = tuple(int(x) for x in np.median(_c[_m], 0)) if _m.sum() > 20 else (249, 126, 31)
print('barva kůže', SKIN, 'z', int(_m.sum()), 'vzorků')
HOPPY_TEX = {}
hg = Glb(HOPPY)
for im in hg.j['images']:
    HOPPY_TEX[im['name']] = Image.open(io.BytesIO(bytes(hg.image_bytes(hg.j['images'].index(im))))).convert('RGBA')

EYE_Y, EYE_X = 0.92, 0.10        # středy namalovaných očí
MOUTH_Y = 0.79

def decal(name, rect, draw, eps, center):
    """rect=(x0,y0,x1,y1) v souřadnicích modelu (pohled zepředu). draw(img, to_px) kreslí do RGBA obrázku."""
    x0, y0, x1, y1 = rect
    c = hp[tri].mean(1)
    sel = (c[:, 0] > x0 - 0.02) & (c[:, 0] < x1 + 0.02) & (c[:, 1] > y0 - 0.02) & (c[:, 1] < y1 + 0.02) & (c[:, 2] > 0.05)
    t = tri[sel]
    P = hp + hn * eps
    U = np.c_[(hp[:, 0] - x0) / (x1 - x0), (y1 - hp[:, 1]) / (y1 - y0)]
    W_, H_ = 512, max(64, int(512 * (y1 - y0) / (x1 - x0)))
    im = Image.new('RGBA', (W_, H_), (0, 0, 0, 0))
    to_px = lambda x, y: ((x - x0) / (x1 - x0) * W_, (y1 - y) / (y1 - y0) * H_)
    draw(im, to_px, W_ / (x1 - x0))
    buf = io.BytesIO(); im.save(buf, 'PNG')
    tex = w.image(buf.getvalue(), name)
    w.j['materials'].append({'name': 'Mat_' + name, 'alphaMode': 'BLEND',
                             'pbrMetallicRoughness': {'baseColorTexture': {'index': tex}, 'metallicFactor': 0.0, 'roughnessFactor': 0.6}})
    # uzel s počátkem ve středu nálepky (otáčení/zrcadlení kolem něj, jako u Hoppy)
    add_mesh(name, 'Head', P, hn, U, t.reshape(-1), len(w.j['materials']) - 1, translation=np.array(center) - BW['Head'])
    im.save(os.path.join(os.path.dirname(OUT) or '.', '.decal_' + name + '.png')) if os.environ.get('DECAL_DEBUG') else None

def soft(im, shape_fn, blur):
    """Neprůhledná „kůže" s měkkým okrajem, ať zakrytí není poznat."""
    mask = Image.new('L', im.size, 0); shape_fn(ImageDraw.Draw(mask))
    mask = mask.filter(ImageFilter.GaussianBlur(blur))
    layer = Image.new('RGBA', im.size, SKIN + (255,)); layer.putalpha(mask)
    im.alpha_composite(layer)

def arc(d, to_px, ppu, cx, cy, wdt, h, thick, up=True):
    """Oblouček (∩ když up, jinak ∪) – zavřená očka / úsměv."""
    pts = []
    for k in range(41):
        s = -1 + 2 * k / 40
        y = cy + (h * (1 - s * s) if up else -h * (1 - s * s))
        pts.append(to_px(cx + s * wdt / 2, y))
    d.line(pts, fill=(25, 18, 18, 255), width=max(2, int(thick * ppu)), joint='curve')
    r = thick * ppu / 2
    for px, py in (pts[0], pts[-1]): d.ellipse([px - r, py - r, px + r, py + r], fill=(25, 18, 18, 255))

# zavřená očka: zakryje namalované oči (obvaz nechá) a nakreslí obloučky
def eye_covers(im, to_px):
    def covers(d):
        for sx in (-1, 1):
            a = to_px(sx * EYE_X - 0.072, EYE_Y + 0.115); b = to_px(sx * EYE_X + 0.072, EYE_Y - 0.115)
            d.ellipse([a[0], a[1], b[0], b[1]], fill=255)
    soft(im, covers, 2)
    soft(im, covers, 2)          # dvakrát = plně neprůhledný střed, jen úzký měkký okraj

def draw_eyes(im, to_px, ppu):          # ^ ^ (radost, mrknutí)
    eye_covers(im, to_px)
    d = ImageDraw.Draw(im)
    for sx in (-1, 1): arc(d, to_px, ppu, sx * EYE_X, EYE_Y - 0.02, 0.10, 0.04, 0.016, up=True)
decal('Face_EyesClosed', (-0.20, 0.78, 0.20, 1.06), draw_eyes, 0.0025, (0, EYE_Y, 0))

def draw_uwu(im, to_px, ppu):           # u u
    eye_covers(im, to_px)
    d = ImageDraw.Draw(im)
    for sx in (-1, 1): arc(d, to_px, ppu, sx * EYE_X, EYE_Y + 0.015, 0.09, 0.035, 0.016, up=False)
decal('Face_EyesUwu', (-0.20, 0.78, 0.20, 1.06), draw_uwu, 0.0026, (0, EYE_Y, 0))

# úsměv místo smutné pusy (základní pusa)
def draw_smile(im, to_px, ppu):
    soft(im, lambda d: d.ellipse([*to_px(-0.075, MOUTH_Y + 0.045), *to_px(0.075, MOUTH_Y - 0.045)], fill=255), 3)
    arc(ImageDraw.Draw(im), to_px, ppu, 0, MOUTH_Y + 0.012, 0.085, 0.032, 0.012, up=False)
decal('Face_MouthClosed', (-0.11, 0.72, 0.11, 0.86), draw_smile, 0.002, (0, MOUTH_Y, 0))

# otevřená pusa (mluvení) – stejná kresba jako u Hoppy
def draw_open(im, to_px, ppu):
    soft(im, lambda d: d.ellipse([*to_px(-0.075, MOUTH_Y + 0.045), *to_px(0.075, MOUTH_Y - 0.045)], fill=255), 3)
    m = HOPPY_TEX['Face_MouthOpen']
    a = to_px(-0.06, MOUTH_Y + 0.03); b = to_px(0.06, MOUTH_Y - 0.03)
    im.alpha_composite(m.resize((int(b[0] - a[0]), int(b[1] - a[1]))), (int(a[0]), int(a[1])))
decal('Face_MouthOpen', (-0.11, 0.72, 0.11, 0.86), draw_open, 0.003, (0, MOUTH_Y, 0))

# blush na tvářích
for side, nm in ((1, 'Face_BlushLeft'), (-1, 'Face_BlushRight')):
    def draw_blush(im, to_px, ppu, side=side):
        bl = HOPPY_TEX['Blush']
        a = to_px(side * 0.175 - 0.055, 0.86); b = to_px(side * 0.175 + 0.055, 0.80)
        im.alpha_composite(bl.resize((int(b[0] - a[0]), int(b[1] - a[1]))), (int(a[0]), int(a[1])))
    rx = (side * 0.175 - 0.07, side * 0.175 + 0.07)
    decal(nm, (min(rx), 0.78, max(rx), 0.88), draw_blush, 0.0028, (side * 0.175, 0.83, 0))

# ---------------------------------------------------------------- 5) animace z Hoppy
def qmul(a, b):
    x1, y1, z1, w1 = a.T; x2, y2, z2, w2 = b.T
    return np.stack([w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2, w1*w2 - x1*x2 - y1*y2 - z1*z2], 1)

def qsample(times, vals, t):
    """Lineární (nlerp) hodnota quaternionu v časech t."""
    out = np.zeros((len(t), 4))
    for k, tt in enumerate(t):
        j = np.searchsorted(times, tt)
        if j <= 0: out[k] = vals[0]; continue
        if j >= len(times): out[k] = vals[-1]; continue
        f = (tt - times[j-1]) / max(times[j] - times[j-1], 1e-6)
        a_, b_ = vals[j-1], vals[j] * (1 if np.dot(vals[j-1], vals[j]) >= 0 else -1)
        q = a_ * (1 - f) + b_ * f; out[k] = q / np.linalg.norm(q)
    return out

for an in hg.j.get('animations', []):
    ch_out, smp_out = [], []
    # Copper má ruku z jednoho kusu: rotace lokte (LowerArm) se přičte k rameni
    lower = {}
    for ch in an['channels']:
        nm = hg.j['nodes'][ch['target']['node']]['name']
        if nm in ('LeftLowerArm', 'RightLowerArm') and ch['target']['path'] == 'rotation':
            s_ = an['samplers'][ch['sampler']]
            lower[nm.replace('Lower', 'Upper')] = (hg.acc(s_['input']).reshape(-1).astype(float), hg.acc(s_['output']).astype(float))
    for ch in an['channels']:
        tname = hg.j['nodes'][ch['target']['node']]['name']
        if tname not in bone_idx: continue          # obličej a chybějící kosti přeskočit
        s = an['samplers'][ch['sampler']]
        inp = hg.acc(s['input']).astype(np.float32).reshape(-1)
        out = hg.acc(s['output']).astype(np.float32)
        if tname in lower and ch['target']['path'] == 'rotation' and s.get('interpolation', 'LINEAR') != 'CUBICSPLINE':
            lt, lv = lower[tname]
            t_all = np.union1d(inp.astype(float), lt)
            up = qsample(inp.astype(float), out.astype(float), t_all)
            q = qmul(up, qsample(lt, lv, t_all))
            inp = t_all.astype(np.float32); out = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
        if an['name'] == 'Wave' and tname == 'RightUpperArm' and ch['target']['path'] == 'rotation':
            # Copper má velkou hlavu – mává rukou víc do strany, ať ji hlava nezakryje
            dur = float(inp.max())
            inp = np.linspace(0, dur, 49).astype(np.float32)
            ease = np.clip(np.minimum(inp / 0.3, (dur - inp) / 0.3), 0, 1)
            # ruka dopředu (před chomáč srsti) a do strany, mává nahoru-dolů
            ang = -np.radians(80 + 22 * np.sin(2 * np.pi * inp / 0.6)) * ease
            fwd = -np.radians(40) * ease
            qz = np.stack([np.zeros_like(ang), np.zeros_like(ang), np.sin(ang / 2), np.cos(ang / 2)], 1)
            qx = np.stack([np.sin(fwd / 2), np.zeros_like(fwd), np.zeros_like(fwd), np.cos(fwd / 2)], 1)
            out = qmul(qz, qx).astype(np.float32)
        smp_out.append({'input': w.accessor(inp, minmax=True), 'output': w.accessor(out), 'interpolation': s.get('interpolation', 'LINEAR')})
        ch_out.append({'sampler': len(smp_out) - 1, 'target': {'node': bone_idx[tname], 'path': ch['target']['path']}})
    if ch_out: w.j['animations'].append({'name': an['name'], 'channels': ch_out, 'samplers': smp_out})

w.save(OUT)
print('Copper uložen:', OUT, 'meshů', len(w.j['meshes']), 'animací', len(w.j['animations']), 'scale', round(S, 4))
