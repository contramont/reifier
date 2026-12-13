"""Tests of examples/matrices.py: the layout and levels of a matrix, and its PNG file."""

import struct
import zlib

import matrices
import numpy as np
import pytest

# One block of two features and two hidden units: unit 0 has only feature 0, unit 1 only feature 1.
BLOCK = (
    np.array([[1.0, 0], [0, 2]]),  # w_gate
    np.array([[3.0, 0], [0, -4]]),  # w_value
    np.array([[5.0, 0], [0, 6]]),  # w_out: a column for each hidden unit
)
# Three hidden units of three features: 0 and 1 the circuit's, 2 a trained model's, and unit 2 the
# trained model's. The weights 7, 8 and 9 are across the boundary between them.
CROSSED = (
    np.array([[1.0, 0, 7], [0, 2, 0], [8, 0, 3]]),
    np.array([[3.0, 0, 0], [0, 4, 0], [0, 0, -5]]),
    np.array([[5.0, 0, 9], [0, 6, 0], [0, 0, 10]]),
)


def wider(block, features: int):
    """`block` with features of no weight after its own, `features` in all."""
    more = features - block[0].shape[1]
    return (np.pad(block[0], ((0, 0), (0, more))), np.pad(block[1], ((0, 0), (0, more))),
            np.pad(block[2], ((0, more), (0, 0))))  # fmt: skip


def test_the_rows_of_a_matrix_are_as_few_as_keep_it_as_high_as_it_is_wide_and_divide_them():
    assert [matrices.factor(614400, 1652), matrices.factor(409600, 1652)] == [320, 200]
    assert [matrices.factor(286720, 1100), matrices.factor(573440, 1100)] == [256, 512]
    assert matrices.factor(7, 2) == 1 and matrices.factor(3, 8) == 1


def test_a_unit_is_two_rows_in_each_part_and_a_row_of_the_matrix_the_largest_of_a_run():
    rows = [[0, 6], [0, 6], [5, 0], [5, 0], [0, 4], [0, 2], [3, 0], [1, 0]]  # the top row first
    assert np.array_equal(matrices.matrix([wider(BLOCK, 8)])[:, :2], rows)  # 8 rows: 1 to a row
    assert np.array_equal(matrices.matrix([BLOCK]), [[5, 6], [3, 4]])  # 2 rows: 4 to a row
    # 24 rows of 3 blocks, 4 features: 6 to a row, which hold the ends of two parts or blocks.
    found = matrices.matrix([wider(BLOCK, 4)] * 3)
    assert np.array_equal(found[:, :2], [[5, 6], [5, 6], [3, 6], [5, 4]]) and not found[:, 2:].any()


def test_every_weight_is_drawn_and_with_a_trained_model_none_across_the_boundary():
    assert np.array_equal(matrices.matrix([CROSSED]), [[9, 6, 10], [8, 0, 5], [3, 4, 7]])
    # The circuit's two units on the left, the trained model's on the right, twice as high.
    sides = [[0, 6, 10], [5, 0, 10], [0, 4, 5], [3, 0, 3]]
    assert np.array_equal(matrices.matrix([CROSSED], trained=1, units=1), sides)
    five = tuple(np.pad(matrix, ((0, 2), (0, 0))) for matrix in CROSSED[:2]) + (
        np.pad(CROSSED[2], ((0, 0), (0, 2))),
    )
    with pytest.raises(AssertionError, match="no whole number"):  # 3 units of the circuit's to 2
        matrices.matrix([five], trained=1, units=2)


def test_a_column_may_be_several_features_that_divide_each_side_and_shows_the_largest():
    # Features 0 and 1 in a column, 2 and 3 in another, and 4 native rows a row (see above).
    assert np.array_equal(matrices.matrix([wider(BLOCK, 4)], columns=2), [[6, 0], [4, 0]])
    sides = matrices.matrix([wider(CROSSED, 4)], trained=2, units=1, columns=2)
    assert np.array_equal(sides, [[6, 10], [4, 5]])  # 8 native rows: 4 to a row
    with pytest.raises(AssertionError, match="2 features a column do not divide"):
        matrices.matrix([CROSSED], trained=1, units=1, columns=2)


def test_levels_are_zero_for_zero_and_ranges_of_ranks_of_the_whole_matrix_up_to_7():
    magnitudes = np.array([[0, 5, 1], [9, 5, np.inf]])  # 4 different magnitudes: 7/4 a rank
    assert np.array_equal(matrices.levels(magnitudes), [[0, 4, 2], [6, 4, 7]])
    assert np.array_equal(matrices.levels(np.arange(8.0)), np.arange(8))


def test_a_png_file_holds_the_levels_as_indices_of_a_palette_of_greys_4_bits_a_pixel():
    assert matrices.palette() == bytes(
        g for g in [0, 119, 141, 164, 187, 210, 232, 255] for _ in "rgb"
    )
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
    assert chunks[b"PLTE"] == matrices.palette()
    raw = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(5, 3)
    assert not raw[:, 0].any()  # no filter on any row
    nibbles = np.stack([raw[:, 1:] >> 4, raw[:, 1:] & 15], axis=2).reshape(5, 4)
    assert np.array_equal(nibbles[:, :3], level) and not nibbles[:, 3].any()


def test_read_gives_back_the_levels_of_a_png_file_and_the_greys_of_its_palette():
    level = np.arange(15, dtype=np.uint8).reshape(5, 3) % 8
    found, greys = matrices.read(matrices.png(level))
    assert np.array_equal(found, level) and bytes(greys) == matrices.palette()[::3]
