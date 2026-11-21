"""Malá knihovna pro čtení/zápis GLB (numpy). Používá ji build_copper.py."""
import json, struct
import numpy as np

CT = {5126: np.float32, 5123: np.uint16, 5121: np.uint8, 5125: np.uint32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


class Glb:
    def __init__(self, path):
        raw = open(path, 'rb').read()
        jl = struct.unpack('<I', raw[12:16])[0]
        self.j = json.loads(raw[20:20 + jl])
        bo = 20 + jl
        bl = struct.unpack('<I', raw[bo:bo + 4])[0]
        self.bin = raw[bo + 8:bo + 8 + bl]

    def acc(self, i):
        a = self.j['accessors'][i]; bv = self.j['bufferViews'][a['bufferView']]
        dt = CT[a['componentType']]; n = NC[a['type']]
        off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        isz = np.dtype(dt).itemsize; stride = bv.get('byteStride', 0)
        if stride and stride != n * isz:
            out = np.zeros((a['count'], n), dt)
            for k in range(a['count']):
                out[k] = np.frombuffer(self.bin, dt, n, off + k * stride)
            return out
        return np.frombuffer(self.bin, dt, a['count'] * n, off).reshape(a['count'], n).copy()

    def image_bytes(self, img_index):
        bv = self.j['bufferViews'][self.j['images'][img_index]['bufferView']]
        o = bv.get('byteOffset', 0)
        return self.bin[o:o + bv['byteLength']]

    def node_world(self):
        nodes = self.j['nodes']; par = {}
        for i, n in enumerate(nodes):
            for c in n.get('children', []): par[c] = i
        def local(n):
            if 'matrix' in n: return np.array(n['matrix'], float).reshape(4, 4).T
            m = np.eye(4)
            t = n.get('translation', [0, 0, 0]); r = n.get('rotation', [0, 0, 0, 1]); s = n.get('scale', [1, 1, 1])
            x, y, z, w = r
            R = np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                          [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                          [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])
            m[:3, :3] = R * np.array(s); m[:3, 3] = t
            return m
        W = {}
        def world(i):
            if i in W: return W[i]
            m = local(nodes[i]); p = par.get(i)
            W[i] = (world(p) @ m) if p is not None else m
            return W[i]
        for i in range(len(nodes)): world(i)
        return W


class Writer:
    """Skládá nový GLB: buffery se přidávají přes add_*()."""
    def __init__(self):
        self.j = {'asset': {'version': '2.0', 'generator': 'hoppy tools'}, 'scene': 0, 'scenes': [{'nodes': [0]}],
                  'nodes': [], 'meshes': [], 'materials': [], 'textures': [], 'images': [], 'samplers': [],
                  'accessors': [], 'bufferViews': [], 'buffers': [], 'animations': []}
        self.bin = bytearray()

    def view(self, data, target=None):
        off = len(self.bin); self.bin.extend(data)
        while len(self.bin) % 4: self.bin.append(0)
        v = {'buffer': 0, 'byteOffset': off, 'byteLength': len(data)}
        if target: v['target'] = target
        self.j['bufferViews'].append(v)
        return len(self.j['bufferViews']) - 1

    def accessor(self, arr, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        ct = {np.float32: 5126, np.uint16: 5123, np.uint32: 5125, np.uint8: 5121}[arr.dtype.type]
        n = 1 if arr.ndim == 1 else arr.shape[1]
        typ = {1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4'}[n]
        a = {'bufferView': self.view(arr.tobytes(), target), 'componentType': ct, 'count': int(arr.shape[0]), 'type': typ}
        if minmax:
            a['min'] = np.atleast_1d(arr.min(0)).astype(float).tolist(); a['max'] = np.atleast_1d(arr.max(0)).astype(float).tolist()
        self.j['accessors'].append(a)
        return len(self.j['accessors']) - 1

    def image(self, png_bytes, name):
        bv = self.view(png_bytes)
        self.j['images'].append({'bufferView': bv, 'mimeType': 'image/png', 'name': name})
        if not self.j['samplers']: self.j['samplers'].append({'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071})
        self.j['textures'].append({'source': len(self.j['images']) - 1, 'sampler': 0, 'name': name})
        return len(self.j['textures']) - 1

    def save(self, path):
        for k in [k for k, v in self.j.items() if v == []]: del self.j[k]
        self.j['buffers'] = [{'byteLength': len(self.bin)}]
        js = json.dumps(self.j, separators=(',', ':')).encode()
        while len(js) % 4: js += b' '
        total = 12 + 8 + len(js) + 8 + len(self.bin)
        with open(path, 'wb') as f:
            f.write(struct.pack('<III', 0x46546C67, 2, total))
            f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
            f.write(struct.pack('<II', len(self.bin), 0x004E4942)); f.write(self.bin)
