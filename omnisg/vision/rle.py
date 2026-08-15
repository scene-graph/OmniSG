"""COCO-style compressed RLE for binary masks — pure Python/NumPy, no pycocotools.

存储格式（schema 的 `mask_rle` 字符串）: "{h}x{w}:{counts}"，counts 为 COCO
压缩 RLE 字符流（列主序 run-length + LEB128 变长编码 + 差分，字符偏移 48）。
前端 app.js 中有对应的 JS 解码器；两端必须与本实现保持一致。
"""
from __future__ import annotations

import numpy as np


def encode_mask(mask: np.ndarray) -> str:
    """mask: HxW bool/0-1 数组 → "{h}x{w}:{counts}"。"""
    mask = np.asarray(mask, dtype=np.uint8)
    h, w = mask.shape
    pixels = mask.flatten(order="F")  # COCO 约定列主序
    # run-length：约定第一段是 0 的个数（可为 0）
    change = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    boundaries = np.concatenate(([0], change, [pixels.size]))
    counts = np.diff(boundaries).tolist()
    if pixels.size and pixels[0] == 1:
        counts = [0] + counts
    return f"{h}x{w}:{_encode_counts(counts)}"


def decode_mask(rle: str) -> np.ndarray:
    """"{h}x{w}:{counts}" → HxW bool 数组。"""
    header, counts_str = rle.split(":", 1)
    h, w = (int(v) for v in header.split("x"))
    counts = _decode_counts(counts_str)
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for c in counts:
        if val:
            flat[pos:pos + c] = True
        pos += c
        val = not val
    return flat.reshape((h, w), order="F")


def _encode_counts(counts: list[int]) -> str:
    out: list[str] = []
    for i, x in enumerate(counts):
        if i > 2:
            x -= counts[i - 2]  # COCO 差分：与前一同类 run 的差
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = not ((x == 0 and not (c & 0x10)) or (x == -1 and (c & 0x10)))
            if more:
                c |= 0x20
            out.append(chr(c + 48))
    return "".join(out)


def _decode_counts(s: str) -> list[int]:
    counts: list[int] = []
    p = 0
    while p < len(s):
        x, k = 0, 0
        while True:
            c = ord(s[p]) - 48
            p += 1
            x |= (c & 0x1F) << (5 * k)
            k += 1
            if not (c & 0x20):
                if c & 0x10:
                    x |= -1 << (5 * k)
                break
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts
