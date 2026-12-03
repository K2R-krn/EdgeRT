"""ert_format.py - Python writer for .ert files (mirror of src/format.cpp).

Kept deliberately small: the C++ loader is the specification. If you change
the layout here, change src/format.cpp too and bump the version.
"""
import struct

import numpy as np

MAGIC = b"EDGERT\x00\x01"
VERSION = 1
ALIGN = 64

DTYPES = {np.dtype("float32"): 0, np.dtype("int8"): 1, np.dtype("int32"): 2,
          np.dtype("uint8"): 3, np.dtype("int64"): 4}
ATTR_INT, ATTR_FLOAT, ATTR_INTS, ATTR_FLOATS, ATTR_STRING = range(5)


def _align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


class Value:
    def __init__(self, name, dtype="float32", shape=(), data=None):
        self.name = name
        self.dtype = np.dtype(dtype if data is None else data.dtype)
        self.shape = tuple(int(d) for d in (shape if data is None else data.shape))
        self.data = None if data is None else np.ascontiguousarray(data)
        self.scales, self.zero_points, self.axis = [], [], -1


class Node:
    def __init__(self, op, name, inputs, outputs, attrs=None):
        self.op, self.name = op, name
        self.inputs, self.outputs = list(inputs), list(outputs)
        self.attrs = dict(attrs or {})


class Graph:
    def __init__(self):
        self.values, self.nodes, self.inputs, self.outputs = [], [], [], []
        self._index = {}

    def add_value(self, v):
        self._index[v.name] = len(self.values)
        self.values.append(v)
        return len(self.values) - 1

    def index(self, name):
        return self._index[name]

    def has(self, name):
        return name in self._index


def _str(b, s):
    raw = s.encode()
    b += struct.pack("<I", len(raw)) + raw


def _header(g, offsets):
    b = bytearray(MAGIC)
    b += struct.pack("<II", VERSION, 0)
    b += struct.pack("<I", len(g.values))
    for v, off in zip(g.values, offsets):
        _str(b, v.name)
        b += struct.pack("<BB", DTYPES[v.dtype], len(v.shape))
        b += struct.pack(f"<{len(v.shape)}q", *v.shape)
        b += struct.pack("<B", v.data is not None)
        b += struct.pack(f"<I{len(v.scales)}f", len(v.scales), *v.scales)
        b += struct.pack(f"<I{len(v.zero_points)}i", len(v.zero_points), *v.zero_points)
        b += struct.pack("<iQQ", v.axis, off, 0 if v.data is None else v.data.nbytes)
    b += struct.pack("<I", len(g.nodes))
    for n in g.nodes:
        _str(b, n.op)
        _str(b, n.name)
        b += struct.pack(f"<I{len(n.inputs)}i", len(n.inputs), *n.inputs)
        b += struct.pack(f"<I{len(n.outputs)}i", len(n.outputs), *n.outputs)
        b += struct.pack("<I", len(n.attrs))
        for key in sorted(n.attrs):  # sorted: matches std::map order in C++
            val = n.attrs[key]
            _str(b, key)
            if isinstance(val, bool) or isinstance(val, int):
                b += struct.pack("<Bq", ATTR_INT, int(val))
            elif isinstance(val, float):
                b += struct.pack("<Bf", ATTR_FLOAT, val)
            elif isinstance(val, str):
                b += struct.pack("<B", ATTR_STRING)
                _str(b, val)
            elif all(isinstance(x, int) for x in val):
                b += struct.pack(f"<BI{len(val)}q", ATTR_INTS, len(val), *val)
            else:
                b += struct.pack(f"<BI{len(val)}f", ATTR_FLOATS, len(val), *val)
    b += struct.pack(f"<I{len(g.inputs)}i", len(g.inputs), *g.inputs)
    b += struct.pack(f"<I{len(g.outputs)}i", len(g.outputs), *g.outputs)
    return b


def save(g, path):
    offsets = [0] * len(g.values)
    cursor = _align(len(_header(g, offsets)))
    for i, v in enumerate(g.values):
        if v.data is not None:
            offsets[i] = cursor
            cursor = _align(cursor + v.data.nbytes)
    header = _header(g, offsets)
    with open(path, "wb") as f:
        f.write(header + b"\x00" * (_align(len(header)) - len(header)))
        for v in g.values:
            if v.data is not None:
                raw = v.data.tobytes()
                f.write(raw + b"\x00" * (_align(len(raw)) - len(raw)))
