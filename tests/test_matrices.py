"""Tests of examples/matrices.py: the layout and levels of a matrix, and its PNG file."""

import struct
import zlib

import matrices
import numpy as np

# One block of two features and two hidden units: unit 0 has only feature 0, unit 1 only feature 1.
BLOCK = (
    np.array([[1.0, 0], [0, 2]]),  # w_gate
    np.array([[3.0, 0], [0, -4]]),  # w_value
    np.array([[5.0, 0], [0, 6]]),  # w_out: a column for each hidden unit
)


def test_a_unit_is_two_rows_in_each_part_and_a_row_of_the_matrix_is_the_largest_of_shrink(
    monkeypatch,
):
    monkeypatch.setattr(matrices, "SHRINK", 1)
    rows = [[0, 6], [0, 6], [5, 0], [5, 0], [0, 4], [0, 2], [3, 0], [1, 0]]  # the top row first
    assert np.array_equal(matrices.matrix([BLOCK]), rows)
    monkeypatch.setattr(matrices, "SHRINK", 2)
    assert np.array_equal(matrices.matrix([BLOCK]), [[0, 6], [5, 0], [0, 4], [3, 0]])
    monkeypatch.setattr(matrices, "SHRINK", 4)  # the units of a part in one row
    assert np.array_equal(matrices.matrix([BLOCK, BLOCK]), [[5, 6], [3, 4], [5, 6], [3, 4]])


def test_with_trained_features_each_side_has_its_own_hidden_units_at_one_scale(monkeypatch):
    monkeypatch.setattr(matrices, "SHRINK", 1)
    # Unit 0 is on the circuit's side, feature 0, and unit 1 on the model's: the bottom rows.
    rows = [[5, 6], [5, 6], [3, 4], [1, 2]]
    assert np.array_equal(matrices.matrix([BLOCK], trained=1), rows)
    both = (np.ones((2, 2)), np.ones((2, 2)), np.ones((2, 2)))  # both units on both sides
    drawn = matrices.matrix([BLOCK, both], trained=1)  # a part is 4 rows: 0 above a lone unit
    padded = [[0, 0], [0, 0], [5, 6], [5, 6], [0, 0], [0, 0], [3, 4], [1, 2]]
    assert np.array_equal(drawn[:8], np.ones((8, 2))) and np.array_equal(drawn[8:], padded)


def test_levels_are_zero_for_zero_and_ranks_of_the_whole_matrix_up_to_7():
    magnitudes = np.array([[0, 5, 1], [9, 5, np.inf]])  # 4 different magnitudes: 7/4 a rank
    assert np.array_equal(matrices.levels(magnitudes), [[0, 4, 2], [6, 4, 7]])
    assert np.array_equal(matrices.levels(np.arange(8.0)), np.arange(8))


def test_a_png_file_holds_the_levels_as_indices_of_a_palette_of_greys_4_bits_a_pixel():
    level = np.arange(15, dtype=np.uint8).reshape(5, 3) % 8  # an odd width
    data = matrices.png(level)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, at = {}, 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        kind, body = data[at + 4 : at + 8], data[at + 8 : at + 8 + length]
        assert struct.unpack(">I", data[at + 8 + length : at + 12 + length])[0] == zlib.crc32(
            kind + body
        )
        chunks[kind] = body
        at += 12 + length
    assert struct.unpack(">IIBBBBB", chunks[b"IHDR"]) == (3, 5, 4, 3, 0, 0, 0)
    assert chunks[b"PLTE"] == bytes(round(255 * k / 7) for k in range(8) for _ in range(3))
    raw = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(5, 3)
    assert not raw[:, 0].any()  # no filter on any row
    nibbles = np.stack([raw[:, 1:] >> 4, raw[:, 1:] & 15], axis=2).reshape(5, 4)
    assert np.array_equal(nibbles[:, :3], level) and not nibbles[:, 3].any()
