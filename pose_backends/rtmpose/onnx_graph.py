"""
Minimal ONNX graph cut (standard library only), used once on the downloaded YOLOX detector.

OpenCV DNN fixes output shapes on the first run, so the detector's built-in NMS (whose output size
changes with the number of people) fails on the next frame with a different count. Cutting the graph
at the decoded boxes / class scores gives fixed-size outputs; NMS then runs in Python.
Only the protobuf fields needed for this are read: graph (7), its nodes (1) and outputs (12).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple, Union

def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7F) << s; s += 7
        if c < 0x80:
            return r, i

def _enc_varint(n):
    out = bytearray()
    while True:
        c = n & 0x7F; n >>= 7
        if n:
            out.append(c | 0x80)
        else:
            out.append(c); return bytes(out)

def _fields(b):
    """Yields (field, wire_type, value, raw_bytes_of_whole_field)."""
    i = 0
    while i < len(b):
        start = i
        k, i = _varint(b, i); f, wt = k >> 3, k & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 2:
            n, i = _varint(b, i); v = b[i:i + n]; i += n
        elif wt == 1:
            v = b[i:i + 8]; i += 8
        elif wt == 5:
            v = b[i:i + 4]; i += 4
        else:
            raise ValueError("unsupported wire type")
        yield f, wt, v, b[start:i]

def _ld(field, payload):
    return _enc_varint((field << 3) | 2) + _enc_varint(len(payload)) + payload

def cut_graph(model: bytes, outputs: Sequence[Tuple[str, List[Union[int, str]]]]) -> Tuple[bytes, int, int]:
    """Keeps only the nodes needed for `outputs` [(tensor name, dims)], which become the graph outputs."""
    graph_raw = None
    head = bytearray(); tail = bytearray(); seen_graph = False
    for f, wt, v, raw in _fields(model):
        if f == 7 and wt == 2:
            graph_raw = v; seen_graph = True
        elif not seen_graph:
            head += raw
        else:
            tail += raw
    nodes = []
    other = []
    for f, _wt, v, raw in _fields(graph_raw):
        if f == 1:
            ins, outs = [], []
            for nf, _, nv, _ in _fields(v):
                if nf == 1: ins.append(nv.decode())
                elif nf == 2: outs.append(nv.decode())
            nodes.append((ins, outs, raw))
        elif f == 12:
            continue  # old graph outputs
        else:
            other.append((f, raw))
    need = {n for n, _ in outputs}; keep = [False] * len(nodes)
    for idx in range(len(nodes) - 1, -1, -1):
        ins, outs, _ = nodes[idx]
        if need.intersection(outs):
            keep[idx] = True; need.update(ins)
    def _ttype(dims):
        shape = b"".join(
            _ld(1, (_enc_varint((1 << 3) | 0) + _enc_varint(d)) if isinstance(d, int) else _ld(2, d.encode()))
            for d in dims
        )
        tensor = _enc_varint((1 << 3) | 0) + _enc_varint(1) + _ld(2, shape)  # elem_type FLOAT, shape
        return _ld(1, tensor)
    new_outs = b"".join(_ld(12, _ld(1, name.encode()) + _ld(2, _ttype(dims))) for name, dims in outputs)
    g = bytearray()
    node_iter = iter([raw for (_, _, raw), k in zip(nodes, keep, strict=True) if k])
    wrote_nodes = False
    for f, raw in other:
        if f > 1 and not wrote_nodes:
            g += b"".join(node_iter); wrote_nodes = True
        g += raw
    if not wrote_nodes:
        g += b"".join(node_iter)
    g += new_outs
    return bytes(head) + _ld(7, bytes(g)) + bytes(tail), sum(keep), len(nodes)


__all__ = ["cut_graph"]
