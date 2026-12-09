"""Unit tests for COCO RLE encode/decode (omnisg/vision/rle.py)."""
import numpy as np
import pytest

from omnisg.vision.rle import decode_mask, encode_mask


@pytest.mark.parametrize("shape", [(7, 5), (64, 80), (480, 640), (1, 1)])
def test_roundtrip_random(shape):
    rng = np.random.default_rng(42)
    mask = rng.random(shape) > 0.6
    rle = encode_mask(mask)
    assert rle.startswith(f"{shape[0]}x{shape[1]}:")
    out = decode_mask(rle)
    assert out.shape == shape
    assert np.array_equal(out, mask)


def test_roundtrip_empty_and_full():
    empty = np.zeros((30, 40), dtype=bool)
    full = np.ones((30, 40), dtype=bool)
    assert np.array_equal(decode_mask(encode_mask(empty)), empty)
    assert np.array_equal(decode_mask(encode_mask(full)), full)


def test_roundtrip_blob():
    mask = np.zeros((100, 120), dtype=bool)
    mask[20:70, 30:90] = True
    mask[40:50, 10:20] = True
    out = decode_mask(encode_mask(mask))
    assert np.array_equal(out, mask)
