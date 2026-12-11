"""Zapeče základní obličej (otevřená pusa místo smutné) přímo do textury hlavy Silly Coppera.

Každý texel textury hlavy se přes UV najde na povrchu hlavy, promítne se na pohled zepředu
a vezme se barva ze základního obličeje (vrstva L_copper_mouth_closed.png = kůže přes smutnou
pusu + úsměv, render zepředu: střed y=0.875, poloviční šířka 0.25). Funguje to i přes to, že
textura je na hlavě otočená a převrácená.

Použití:
  python3 tools/bake_copper_face.py characters/Silly_Copper_rigged.glb characters/faces/_layers/L_copper_mouth_closed.png \
      characters/Silly_Copper_rigged.glb characters/Silly_Copper_head_texture.png
"""
import io, json, struct, sys, os
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from glbio import Glb

SRC, FACE, OUT_GLB, OUT_PNG = sys.argv[1:5]
HEAD_Y = 0.809                 # kloub Head (světové y), vrcholy Mesh_Head jsou vůči němu
CY, HW = 0.875, 0.25           # kamera, kterou je vyrenderovaná vrstva obličeje

g = Glb(SRC)
ni = next(i for i, n in enumerate(g.j['nodes']) if n.get('name') == 'Mesh_Head')
prim = g.j['meshes'][g.j['nodes'][ni]['mesh']]['primitives'][0]
pos = g.acc(prim['attributes']['POSITION']).astype(np.float64) + [0, HEAD_Y, 0]
uv = g.acc(prim['attributes']['TEXCOORD_0']).astype(np.float64)
tri = g.acc(prim['indices']).reshape(-1, 3).astype(np.int64)
mat = g.j['materials'][prim['material']]
img_index = g.j['textures'][mat['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
tex = np.asarray(Image.open(io.BytesIO(bytes(g.image_bytes(img_index)))).convert('RGB')).astype(np.float64)
TH, TW = tex.shape[:2]

face = np.asarray(Image.open(FACE).convert('RGBA')).astype(np.float64)
FH, FW = face.shape[:2]
fa = face[..., 3] / 255.0
ys, xs = np.where(fa > 0.003)
fx0, fx1, fy0, fy1 = xs.min(), xs.max(), ys.min(), ys.max()

def to_screen(p):
    return np.c_[(p[:, 0] + HW) / (2 * HW) * FW, (CY + HW - p[:, 1]) / (2 * HW) * FH]

scr = to_screen(pos)
changed = 0
for t in tri:
    P = pos[t]
    if P[:, 2].min() < 0.05: continue                       # jen přední strana hlavy
    S = scr[t]
    if S[:, 0].max() < fx0 or S[:, 0].min() > fx1 or S[:, 1].max() < fy0 or S[:, 1].min() > fy1: continue
    U = uv[t] * [TW, TH]
    # UV trojúhelník přes šev (wrap) přeskočit
    if np.ptp(U[:, 0]) > TW / 2 or np.ptp(U[:, 1]) > TH / 2: continue
    x0, x1 = int(np.floor(U[:, 0].min())), int(np.ceil(U[:, 0].max()))
    y0, y1 = int(np.floor(U[:, 1].min())), int(np.ceil(U[:, 1].max()))
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    a, b, c = U
    den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(den) < 1e-9: continue
    l0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
    l1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
    l2 = 1 - l0 - l1
    inside = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
    if not inside.any(): continue
    sx = l0 * S[0, 0] + l1 * S[1, 0] + l2 * S[2, 0]
    sy = l0 * S[0, 1] + l1 * S[1, 1] + l2 * S[2, 1]
    ix = np.clip(sx.astype(int), 0, FW - 1); iy = np.clip(sy.astype(int), 0, FH - 1)
    al = fa[iy, ix] * inside
    tx = np.clip(gx.astype(int) % TW, 0, TW - 1); ty = np.clip(gy.astype(int) % TH, 0, TH - 1)
    m = al > 0.003
    if not m.any(): continue
    col = face[iy, ix, :3]
    tex[ty[m], tx[m]] = tex[ty[m], tx[m]] * (1 - al[m, None]) + col[m] * al[m, None]
    changed += int(m.sum())

out_img = Image.fromarray(np.clip(tex, 0, 255).astype(np.uint8), 'RGB')
out_img.save(OUT_PNG)
buf = io.BytesIO(); out_img.save(buf, 'PNG', optimize=True); new_png = buf.getvalue()
print('upraveno texelů:', changed)

# ---- výrazové nálepky schovat (měřítko 0,0001 jako u Hoppy) – základ je teď zapečený v textuře
j = g.j; old = g.bin
for n in j['nodes']:
    if n.get('name', '').startswith('Face_'): n['scale'] = [0.0001, 0.0001, 0.0001]

# ---- nový GLB: vyměnit obrázek a přepočítat binární část
target_bv = j['images'][img_index]['bufferView']
newbin = bytearray(); remap = {}
for k, bv in enumerate(j['bufferViews']):
    o = bv.get('byteOffset', 0)
    data = new_png if k == target_bv else old[o:o + bv['byteLength']]
    while len(newbin) % 4: newbin.append(0)
    bv['byteOffset'] = len(newbin); bv['byteLength'] = len(data); newbin.extend(data)
while len(newbin) % 4: newbin.append(0)
j['buffers'][0]['byteLength'] = len(newbin)
js = json.dumps(j, separators=(',', ':')).encode()
while len(js) % 4: js += b' '
with open(OUT_GLB, 'wb') as f:
    f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(newbin)))
    f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
    f.write(struct.pack('<II', len(newbin), 0x004E4942)); f.write(newbin)
print('uloženo', OUT_GLB, OUT_PNG)
