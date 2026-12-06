"""Tests of picture.py: the pixels, the greys and the files of a picture, on small matrices, and
the folded blocks of a small Gemma (see conftest.py)."""

import base64
import struct
import xml.dom.minidom
import zlib
from pathlib import Path

import keccak
import numpy as np
import pytest
from conftest import small_metadata

from reifier import gemma
from reifier.lower import lower
from reifier.picture import DARK, block_pixels, gemma_blocks, picture, png, pool, shade, sheet
from reifier.tiles import tiles
from reifier.transformer import transformer

SPONGE = transformer(keccak.circuit(), keccak.CODES, tiles)  # as examples/pictures.py makes it
SPONGE_BLOCKS = [(block.w_gate, block.w_value, block.w_out) for block in SPONGE.blocks]
# Two blocks of two features. The first has two hidden units, and the second four: the second of
# them has no weights, and each other one has weights in one matrix only. Every weight is another
# number, so that a pixel tells which weight it shows.
FIRST = (np.array([[1, 0], [0, -2]]), np.array([[0, 3], [4, 0]]), np.array([[5, 0], [0, 6]]))
SECOND = (
    np.array([[7, 0], [0, 0], [0, 0], [0, 0]]),
    np.array([[0, 0], [0, 0], [8, 0], [0, 0]]),
    np.array([[0, 0, 0, 9], [0, 0, 0, 10]]),
)


def read_png(file: bytes) -> np.ndarray:
    """The greys [height, width] of a PNG file of picture.png. Each chunk of the file is its
    length, its kind, its data and a checksum of the kind and the data."""
    assert file[:8] == b"\x89PNG\r\n\x1a\n"
    chunks = {}
    start = 8
    while start < len(file):
        length = struct.unpack(">I", file[start : start + 4])[0]
        kind = file[start + 4 : start + 8]
        chunks[kind] = file[start + 8 : start + 8 + length]
        checksum = file[start + 8 + length : start + 12 + length]
        assert struct.unpack(">I", checksum)[0] == zlib.crc32(kind + chunks[kind])
        start += 12 + length
    assert list(chunks) == [b"IHDR", b"IDAT", b"IEND"]
    width, height, *kind_of_image = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert kind_of_image == [8, 0, 0, 0, 0]  # 8 bits a pixel, grey, and nothing else
    lines = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(height, 1 + width)
    assert not lines[:, 0].any()  # each line is stored as it is
    return lines[:, 1:]


def read_picture(text: str) -> np.ndarray:
    """The greys of the image of an SVG file of picture.picture, which must hold nothing else:
    no text. The image must be as large as the file says that the picture is."""
    svg = xml.dom.minidom.parseString(text).documentElement
    assert (svg.namespaceURI, svg.tagName) == ("http://www.w3.org/2000/svg", "svg")
    assert [node.nodeName for node in svg.childNodes] == ["image"]
    link = svg.firstChild.getAttribute("xlink:href")
    assert link.startswith("data:image/png;base64,")
    greys = read_png(base64.b64decode(link.removeprefix("data:image/png;base64,")))
    height, width = map(str, greys.shape)
    for element in (svg, svg.firstChild):
        assert (element.getAttribute("width"), element.getAttribute("height")) == (width, height)
    assert svg.getAttribute("viewBox") == f"0 0 {width} {height}"
    return greys


def test_a_pixel_is_the_largest_magnitude_that_it_covers_or_the_entry_that_it_is_in():
    matrix = np.array([[1, -5, 0, 2], [0, 3, 0, 0], [0, 0, 0, -4]])
    assert pool(matrix, 1, 2).tolist() == [[5, 4]]
    assert pool(matrix, 3, 1).tolist() == [[5], [3], [4]]
    assert pool(matrix[:1, :2], 2, 4).tolist() == [[1, 1, 5, 5], [1, 1, 5, 5]]  # a smaller matrix
    assert pool(matrix, 2, 3).tolist() == [[1, 5, 2], [0, 3, 4]]  # the last pixels cover the more
    not_numbers = np.array([[1, np.nan, 0, -np.inf]])  # a weight that is not a number is infinite
    assert pool(not_numbers, 1, 2).tolist() == [[np.inf, np.inf]]


def test_a_block_is_the_rows_of_w_gate_and_w_value_in_turn_and_w_out_above_them_as_large():
    both = slice(0, 2)  # the features of FIRST and SECOND
    assert block_pixels(FIRST, both, height=4, width=4).tolist() == [
        [1, 1, 0, 0],  # the first hidden unit: its row of w_gate,
        [0, 0, 3, 3],  # and its row of w_value
        [0, 0, 2, 2],  # the second hidden unit
        [4, 4, 0, 0],
        *[[5, 5, 0, 0]] * 2,  # w_out, on its side: the first hidden unit writes feature 0. A
        *[[0, 0, 6, 6]] * 2,  # hidden unit is as high here as its two rows above
    ]
    assert block_pixels(SECOND, both, height=6, width=4).tolist() == [
        *[[7, 7, 0, 0], [0, 0, 0, 0]],  # w_gate of the first hidden unit, and its w_value
        *[[0, 0, 0, 0], [8, 8, 0, 0]],  # the third: the second, which has no weights, is left out
        *[[0, 0, 0, 0]] * 2,
        *[[0, 0, 0, 0]] * 4,
        *[[9, 9, 10, 10]] * 2,  # the last hidden unit writes both features
    ]
    assert block_pixels(FIRST, both, height=2, width=3).tolist() == [
        [1, 1, 3],  # with one row of pixels for a hidden unit, it shows the larger of the two
        [4, 4, 2],
        [5, 5, 0],
        [0, 0, 6],
    ]
    assert not block_pixels(FIRST, slice(2, 2), height=1, width=4).any()  # no feature: zeros


def test_a_sheet_has_the_first_block_at_the_bottom_and_all_blocks_are_equally_high():
    magnitudes = [
        [9, 9, 10, 10],  # w_out of the second block: three hidden units in four rows of pixels
        *[[0, 0, 0, 0]] * 3,
        [0, 0, 0, 0],  # its w_gate and w_value: six rows in four rows of pixels
        [8, 8, 0, 0],
        [0, 0, 0, 0],
        [7, 7, 0, 0],
        *[[0, 0, 6, 6]] * 2,  # the first block: nothing is between the two
        *[[5, 5, 0, 0]] * 2,
        [4, 4, 0, 0],
        [0, 0, 2, 2],
        [0, 0, 3, 3],
        [1, 1, 0, 0],  # w_gate of its first hidden unit is at the bottom, and feature 0 on the left
    ]
    greys = sheet(iter([FIRST, SECOND]), trained=0, width=4, height=16)
    assert np.array_equal(greys, shade(np.array(magnitudes)))
    zeros = tuple(np.zeros_like(matrix) for matrix in FIRST)
    many = (np.ones((40, 2)), np.ones((40, 2)), np.ones((2, 40)))  # 40 hidden units to FIRST's two
    greys = sheet([many, zeros, FIRST], trained=0, width=4, height=56)  # 54 rows: 18 for a block
    assert greys.shape == (54, 4) and greys[:18].any(axis=1).all()  # FIRST, the last, is on top
    assert not greys[18:36].any()  # a block of zeros is black
    assert (greys[36:] == shade(np.arange(7.0))[1]).all()  # all 1: the least of six magnitudes
    assert sheet([FIRST], 0, width=7, height=1).shape == (2, 7)  # a block is two rows at least
    with pytest.raises(AssertionError, match="no block"):
        sheet([], 0, width=4, height=8)
    wider = (np.ones((1, 3)), np.ones((1, 3)), np.ones((3, 1)))  # three features to FIRST's two
    with pytest.raises(AssertionError, match="the blocks differ in features"):
        sheet([FIRST, wider], 0, width=4, height=8)
    for trained in (-1, 3):
        with pytest.raises(AssertionError, match="the stream has 2 features"):
            sheet([FIRST], trained, width=4, height=8)


def test_the_features_of_a_trained_model_are_the_right_side_with_the_hidden_units_that_use_them():
    # Three features of a circuit, then three of a trained model. Hidden unit 0 is the circuit's,
    # units 1 and 2 are the model's, and unit 3 has weights on both, as no unit of beside.py has.
    w_gate = np.array(
        [[1, 0, 2, 0, 0, 0], [0, 0, 0, 3, 4, 0], [0, 0, 0, 0, 5, 0], [6, 0, 0, 0, 0, 7]]
    )
    w_out = np.zeros((6, 4))
    w_out[[1, 3, 5, 4], [0, 1, 2, 3]] = [8, 9, 10, 11]  # unit 0 writes feature 1, and so on
    block = (w_gate, np.zeros((4, 6)), w_out)
    ours, theirs = slice(0, 3), slice(3, 6)
    assert block_pixels(block, ours, height=2, width=3).tolist() == [
        [1, 0, 2],  # units 0 and 3, on the features of the circuit
        [6, 0, 0],
        [0, 8, 0],
        [0, 0, 0],
    ]
    assert block_pixels(block, theirs, height=3, width=3).tolist() == [
        [3, 4, 0],  # units 1, 2 and 3, on the features of the model
        [0, 5, 0],
        [0, 0, 7],
        [9, 0, 0],
        [0, 0, 10],
        [0, 11, 0],  # so every weight of the block is on one side, and on one only
    ]
    alone = (w_gate[1:3], np.zeros((2, 6)), w_out[:, 1:3])  # a block of the model's units only
    greys = sheet([block, alone], trained=3, width=16, height=12)
    left = [block_pixels(each, ours, height=3, width=12) for each in (block, alone)]
    right = [block_pixels(each, theirs, height=3, width=4) for each in (block, alone)]
    # The model's side is a quarter of the width, and each side has greys of its own: its largest
    # magnitude is white, 8 on the left and 11 on the right.
    assert np.array_equal(greys[::-1], np.hstack([shade(np.vstack(left)), shade(np.vstack(right))]))
    assert greys[:, :12].max() == greys[:, 12:].max() == 255
    assert not greys[:6, :12].any() and greys[:6, 12:].any()  # no unit of the circuit: black
    for trained in (0, 6):  # the picture of a circuit alone, or of a model alone, is one side
        whole = shade(block_pixels(block, slice(0, 6), height=6, width=16))[::-1]
        assert np.array_equal(sheet([block], trained, width=16, height=12), whole)


def test_a_grey_is_the_rank_of_a_magnitude_among_the_different_magnitudes_of_its_side():
    pixels = np.array([[0, 0.001, 0.001], [7, 1000, 0]])
    step = (255 - DARK) / 3  # three different magnitudes: the largest is white
    greys = [[0, int(DARK + step), int(DARK + step)], [int(DARK + 2 * step), 255, 0]]
    assert shade(pixels).tolist() == greys
    pixels[1, 1] = np.inf  # the magnitude of a weight does not matter, only its rank
    assert shade(pixels).tolist() == greys
    many = shade(np.arange(1.0, 1001)[None])  # of many magnitudes, none is as dark as DARK,
    assert many.min() == DARK + 1 and (np.bincount(many[0])[DARK + 1 :] > 5).all()  # none unused
    assert shade(np.zeros((2, 2))).tolist() == [[0, 0], [0, 0]]  # pixels of zeros are black


def test_a_png_file_holds_the_greys_and_a_picture_is_an_svg_file_with_that_one_image():
    greys = np.random.default_rng(0).integers(0, 256, (5, 7)).astype(np.uint8)
    assert np.array_equal(read_png(png(greys)), greys)
    drawn = read_picture(picture(SPONGE_BLOCKS, width=200, height=300))
    assert np.array_equal(drawn, sheet(SPONGE_BLOCKS, 0, 200, 300))
    assert drawn.shape == (294, 200)  # seven blocks, each 42 pixels high
    two_sides = read_picture(picture([FIRST], trained=1, width=16, height=12))
    assert np.array_equal(two_sides, sheet([FIRST], 1, 16, 12))
    assert read_picture(picture([FIRST])).shape == (2048, 1024)  # by default


def test_the_first_picture_of_the_readme_is_the_one_that_examples_pictures_py_draws():
    # Another picture means that the code draws another: run examples/pictures.py, look at its
    # pictures, and put them in assets. The other two need the weights of the real Gemma.
    asset = Path(__file__).parent.parent / "assets" / "keccak.svg"
    drawn = read_picture(picture(SPONGE_BLOCKS, height=1024))  # as the example calls it
    assert np.array_equal(read_picture(asset.read_text()), drawn) and drawn.shape == (1022, 1024)


@pytest.mark.parametrize("version", [3, 4], ids=["Gemma 3", "Gemma 4"])
def test_the_blocks_of_a_gemma_have_its_norm_weights_folded_in(version):
    codes = dict(enumerate(keccak.CODES.values(), 5))  # on the tokens from 5 on: the Gemma is small
    lowered = lower(transformer(keccak.circuit(), codes))
    small = small_metadata(version, features=120, hidden_units=1024, layers=8, tokens=300)
    weights = gemma.build_weights(lowered, small.shapes, small.config)
    blocks = list(gemma_blocks(weights, small.config))
    # The eighth layer of the Gemma has no MLP: `weights` lacks its tensors, as none was looked up.
    assert len(blocks) == len(lowered.blocks) == 7
    offset = gemma.norm_offset(small.config)  # a norm of Gemma 3 multiplies by 1 + its weight
    stream = np.random.default_rng(0).standard_normal((4, 120))
    hidden = np.random.default_rng(1).standard_normal((4, 1024))
    for layer, (w_gate, w_value, w_out) in enumerate(blocks):
        name = f"layers.{layer}."
        read = gemma.rms_norm(stream, offset + weights[name + "pre_feedforward_layernorm.weight"])
        over_rms = gemma.rms_norm(stream, 1.0)  # a folded matrix reads the stream over its RMS
        gate = read @ weights[name + "mlp.gate_proj.weight"].T
        value = read @ weights[name + "mlp.up_proj.weight"].T
        assert np.allclose(over_rms @ w_gate.T, gate, atol=1e-4)
        assert np.allclose(over_rms @ w_value.T, value, atol=1e-4)
        post_norm = offset + weights[name + "post_feedforward_layernorm.weight"]
        output = hidden @ weights[name + "mlp.down_proj.weight"].T
        assert np.allclose(hidden @ w_out.T, post_norm * output, atol=1e-4)
        assert np.abs(w_gate).max() > 0 and np.abs(w_out).max() > 0
