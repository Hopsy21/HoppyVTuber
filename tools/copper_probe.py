"""Analýza: kde má Copper na modelu namalované oči a pusu (po přepočtu do souřadnic jako Hoppy)."""
import io, sys
import numpy as np
from PIL import Image
sys.path.insert(0, __import__('os').path.dirname(__file__))
from glbio import Glb

g = Glb(sys.argv[1])
W = g.node_world()
parts = {}
for i, n in enumerate(g.j['nodes']):
    if 'mesh' in n:
        p = g.j['meshes'][n['mesh']]['primitives'][0]
        pos = g.acc(p['attributes']['POSITION']).astype(float)
        pw = (W[i] @ np.c_[pos, np.ones(len(pos))].T).T[:, :3]
        parts[n['name']] = (pw, p)
allp = np.concatenate([v[0] for v in parts.values()])
lo, hi = allp.min(0), allp.max(0)
S = 1.4806 / (hi[1] - lo[1])
body = parts['Object_5'][0]
O = np.array([(lo[0] + hi[0]) / 2, lo[1], (body[:, 2].min() + body[:, 2].max()) / 2])
print('scale', S, 'origin', O)
for k, (pw, _) in parts.items():
    r = (pw - O) * S
    print(k, r.min(0).round(3), r.max(0).round(3))
# hlava: textura a UV
pw, p = parts['Object_18']
uv = g.acc(p['attributes']['TEXCOORD_0']).astype(float)
mat = g.j['materials'][p['material']]
ext = mat.get('extensions', {}).get('KHR_materials_pbrSpecularGlossiness', {})
ti = (mat.get('pbrMetallicRoughness', {}).get('baseColorTexture') or ext.get('diffuseTexture'))['index']
img = Image.open(io.BytesIO(g.image_bytes(g.j['textures'][ti]['source']))).convert('RGB')
a = np.asarray(img).astype(float)
H, Wd = a.shape[:2]
px = np.clip((uv[:, 0] % 1) * Wd, 0, Wd - 1).astype(int); py = np.clip((uv[:, 1] % 1) * H, 0, H - 1).astype(int)
col = a[py, px]
r = (pw - O) * S
dark = col.sum(1) < 150
front = r[:, 2] > 0
for name, sel in [('dark(front)', dark & front)]:
    q = r[sel]; print(name, len(q), q.min(0).round(3), q.max(0).round(3))
    # rozdělit podle x a y na shluky
    xs = q[:, 0]; ys = q[:, 1]
    for lab, m in [('L eye x>0.03', (xs > 0.03) & (ys > 0.85)), ('R eye x<-0.03', (xs < -0.03) & (ys > 0.85)), ('low (mouth) y<0.85', ys < 0.85)]:
        if m.sum(): print(' ', lab, m.sum(), q[m].min(0).round(3), q[m].max(0).round(3))
skin = col[(~dark) & front & (r[:, 1] > 0.75) & (r[:, 1] < 1.05)]
print('skin color', skin.mean(0).round(1))

# husté vzorkování povrchu hlavy (náhodné body v trojúhelnících)
idx = g.acc(p['indices']).reshape(-1, 3).astype(int)
rng = np.random.default_rng(1)
N = 40
bary = rng.dirichlet([1, 1, 1], size=(len(idx), N))
P = np.einsum('tnk,tkd->tnd', bary, r[idx]).reshape(-1, 3)
U = np.einsum('tnk,tkd->tnd', bary, uv[idx]).reshape(-1, 2)
cx = np.clip((U[:, 0] % 1) * Wd, 0, Wd - 1).astype(int); cy = np.clip((U[:, 1] % 1) * H, 0, H - 1).astype(int)
C = a[cy, cx]
fr = P[:, 2] > 0.12
blk = (C.sum(1) < 120) & fr
gray = (abs(C[:, 0] - C[:, 1]) < 25) & (abs(C[:, 1] - C[:, 2]) < 25) & (C.sum(1) > 200) & (C.sum(1) < 600) & fr
def box(m, lab):
    q = P[m]
    if len(q): print(lab, len(q), 'min', q.min(0).round(3), 'max', q.max(0).round(3), 'mean', q.mean(0).round(3))
box(blk & (P[:, 0] > 0.03), 'L eye')
box(blk & (P[:, 0] < -0.01), 'R eye')
box(gray, 'bandage')
# pusa = tmavá čára pod očima mezi nimi
mouth = (C.sum(1) < 300) & fr & (P[:, 1] < 0.84) & (abs(P[:, 0] - 0.013) < 0.08)
box(mouth, 'mouth')
box(blk & (P[:, 1] > 0.84), 'eyes all')
