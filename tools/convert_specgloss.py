"""Převede materiály KHR_materials_pbrSpecularGlossiness (starý Sketchfab export) na standardní
metallic-roughness, aby je správně vykreslil Filament i three.js. Geometrie a textury se nemění.
Použití: python3 tools/convert_specgloss.py vstup.glb výstup.glb
"""
import json, struct, sys

src, dst = sys.argv[1], sys.argv[2]
raw = open(src, 'rb').read()
jl = struct.unpack('<I', raw[12:16])[0]
g = json.loads(raw[20:20 + jl])
binchunk = raw[20 + jl:]
for m in g.get('materials', []):
    sg = m.get('extensions', {}).pop('KHR_materials_pbrSpecularGlossiness', None)
    if sg is None: continue
    pbr = {'metallicFactor': 0.0, 'roughnessFactor': round(1 - 0.6 * sg.get('glossinessFactor', 1.0), 3)}
    if 'diffuseFactor' in sg: pbr['baseColorFactor'] = sg['diffuseFactor']
    if 'diffuseTexture' in sg: pbr['baseColorTexture'] = sg['diffuseTexture']
    m['pbrMetallicRoughness'] = pbr
    if not m['extensions']: del m['extensions']
for k in ('extensionsUsed', 'extensionsRequired'):
    if k in g:
        g[k] = [e for e in g[k] if e != 'KHR_materials_pbrSpecularGlossiness']
        if not g[k]: del g[k]
js = json.dumps(g, separators=(',', ':')).encode()
while len(js) % 4: js += b' '
out = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + len(binchunk)) + struct.pack('<II', len(js), 0x4E4F534A) + js + binchunk
open(dst, 'wb').write(out)
print('ok', dst, len(out))
