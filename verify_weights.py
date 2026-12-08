"""Tarkistaa, että kolmannen osapuolen ONNX-muunnoksen painot ovat samat kuin virallisessa
emotion2vec+ base -mallissa (model.pt).

model.pt luetaan ilman PyTorchia: tiedosto on zip, jonka data.pkl puretaan rajatulla
unpicklerilla (vain tunnetut tensorien rakennusfunktiot sallitaan, mitään koodia ei ajeta)
ja tensorien tavut luetaan suoraan numpyyn.

Käyttö: python -I verify_weights.py model.pt emotion2vec_plus_base.onnx emotion2vec_head.json
"""
import collections
import json
import pickle
import sys
import zipfile

import numpy as np
import onnx
from onnx import numpy_helper

DTYPES = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "BoolStorage": np.bool_,
    "ByteStorage": np.uint8,
}


class StorageType:
    def __init__(self, name):
        self.dtype = DTYPES[name]


def rebuild_tensor(storage, offset, size, stride, *rest):
    if len(size) == 0:
        return storage[offset].copy()
    itemsize = storage.itemsize
    return np.lib.stride_tricks.as_strided(
        storage[offset:], shape=tuple(size), strides=tuple(s * itemsize for s in stride)
    ).copy()


def rebuild_parameter(data, requires_grad, backward_hooks, *rest):
    return data


class SafeUnpickler(pickle.Unpickler):
    def __init__(self, f, archive, prefix):
        super().__init__(f)
        self.archive = archive
        self.prefix = prefix

    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return rebuild_tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            return rebuild_parameter
        if module == "torch" and name in DTYPES:
            return lambda *a: StorageType(name)  # ei kutsuta; tunniste
        if module == "argparse" and name == "Namespace":
            return lambda **kw: dict(kw)
        if module == "omegaconf.dictconfig" or module.startswith("omegaconf"):
            return lambda *a, **kw: None
        raise pickle.UnpicklingError(f"kielletty luokka {module}.{name}")

    def persistent_load(self, pid):
        kind, storage_type, key, location, numel = pid
        assert kind == "storage"
        name = storage_type.__name__ if isinstance(storage_type, type) else None
        dtype = storage_type.dtype if isinstance(storage_type, StorageType) else DTYPES[name]
        raw = self.archive.read(f"{self.prefix}/data/{key}")
        return np.frombuffer(raw, dtype=dtype)


def load_checkpoint(path):
    z = zipfile.ZipFile(path)
    pkl = next(n for n in z.namelist() if n.endswith("/data.pkl"))
    prefix = pkl.rsplit("/", 1)[0]

    class U(SafeUnpickler):
        def find_class(self, module, name):
            if module == "torch" and name in DTYPES:
                return StorageType(name)
            return super().find_class(module, name)

    with z.open(pkl) as f:
        obj = U(f, z, prefix).load()
    return obj


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(obj, np.ndarray):
        out[prefix[:-1]] = obj
    return out


def main(pt_path, onnx_path, head_path):
    ckpt = flatten(load_checkpoint(pt_path))
    print(f"virallisessa mallissa {len(ckpt)} tensoria")
    by_size = collections.defaultdict(list)
    for k, v in ckpt.items():
        by_size[v.size].append(k)

    model = onnx.load(onnx_path)
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    total = sum(a.size for a in inits.values())
    matched = 0
    unmatched = []
    used = set()
    for name, arr in inits.items():
        if arr.size < 16:
            matched += arr.size
            continue
        a = arr.astype(np.float32).ravel()
        found = None
        for k in by_size.get(arr.size, []):
            c = ckpt[k].astype(np.float32)
            for cand in (c.ravel(), c.T.ravel() if c.ndim == 2 else None):
                if cand is not None and np.allclose(a, cand, rtol=0, atol=1e-6):
                    found = k
                    break
            if found:
                break
        if found:
            matched += arr.size
            used.add(found)
        else:
            unmatched.append((name, arr.shape))
    print(f"ONNX-painoja {total:,}, samoja kuin virallisessa {matched:,} ({100 * matched / total:.4f} %)")
    for n, s in unmatched:
        print("  ei vastinetta:", n, s)

    head = json.load(open(head_path))
    w = np.array(head["weight"], dtype=np.float32)
    b = np.array(head["bias"], dtype=np.float32)
    hw = [k for k in ckpt if ckpt[k].shape == w.shape and np.allclose(ckpt[k].astype(np.float32), w, atol=1e-6)]
    hb = [k for k in ckpt if ckpt[k].shape == b.shape and np.allclose(ckpt[k].astype(np.float32), b, atol=1e-6)]
    print("luokittelijan painot:", hw or "EI LÖYTYNYT", "| bias:", hb or "EI LÖYTYNYT")
    print("ensimmäiset ONNX-solmut:", [n.op_type for n in model.graph.node[:12]])
    print("syötteet:", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input])
    print("tulosteet:", [(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output])


if __name__ == "__main__":
    main(*sys.argv[1:4])
