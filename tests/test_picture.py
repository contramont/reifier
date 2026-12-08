"""Tests of picture.py: the pixels, the greys and the files of a picture, on small matrices, and
the folded blocks of a small Gemma (see conftest.py)."""

import re
import xml.dom.minidom

import keccak
import numpy as np
import pytest
from conftest import small_metadata

from reifier import gemma
from reifier.lower import lower
from reifier.picture import DARK, block_pixels, gemma_blocks, picture, pool, shade, sheet, svg
from reifier.tiles import tiles
from reifier.transformer import transformer

SPONGE = transformer(keccak.circuit(), keccak.CODES, tiles)  # each block is one tile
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


def elements(node) -> list:
    """The elements in `node`, which must hold no text but white space."""
    assert all(
        child.nodeType != child.TEXT_NODE or not child.data.strip() for child in node.childNodes
    )
    return [child for child in node.childNodes if child.nodeType == child.ELEMENT_NODE]


def read_lines(lines) -> np.ndarray:
    """The greys of the lines of an SVG file of picture.svg: a path of lines for each grey but
    black, which together cover each pixel once at most."""
    width, height = (int(lines.parentNode.getAttribute(name)) for name in ("width", "height"))
    assert dict(lines.attributes.items()) == {"fill": "none", "transform": "translate(0 .5)"}
    greys = np.zeros((height, width), np.uint8)
    for path in elements(lines):
        assert path.tagName == "path" and sorted(path.attributes.keys()) == ["d", "stroke"]
        grey = int(path.getAttribute("stroke")[1:3], 16)
        assert path.getAttribute("stroke") == "#" + 3 * f"{grey:02x}"
        assert grey > 0 and grey not in greys  # one path for each grey
        d = path.getAttribute("d")
        assert re.fullmatch(r"M\d+ \d+h\d+(m-?\d+ \d+h\d+)*", d)  # a line across each run
        x = y = 0
        for move, right, down, run in re.findall(r"([Mm])(-?\d+) (\d+)h(\d+)", d):
            x, y = (int(right), int(down)) if move == "M" else (x + int(right), y + int(down))
            assert 0 <= x < x + int(run) <= width and y < height
            assert not greys[y, x : x + int(run)].any()  # no pixel is covered twice
            greys[y, x : x + int(run)] = grey
            x += int(run)
    return greys


def rectangles(d: str, high: int) -> list:
    """(row, start, end) of each rectangle `high` rows high of the path `d`, which holds nothing
    else."""
    found = re.findall(r"M(\d+) (\d+)h(\d+)v(\d+)h-(\d+)z", d)
    assert "".join(f"M{a} {y}h{n}v{high}h-{n}z" for a, y, n, *_ in found) == d
    return [(int(y), int(a), int(a) + int(n)) for a, y, n, *_ in found]


def runs_of(row: np.ndarray) -> tuple:
    """The starts and ends of the runs of True in `row`."""
    edges = np.diff(np.concatenate([[0], row.astype(int), [0]]))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def read_picture(text: str) -> np.ndarray:
    """The greys of an SVG file of picture.svg, which must hold nothing else: no text, and no
    image. Under the lines (see `read_lines`), on black, is the ground: a rectangle for each run of
    pixels that are not black in a row, two rows high, in their mean grey, but for a run of one
    grey over black, and all of it only where the pixels are not black."""
    svg = xml.dom.minidom.parseString(text).documentElement
    assert (svg.namespaceURI, svg.tagName) == ("http://www.w3.org/2000/svg", "svg")
    width, height = int(svg.getAttribute("width")), int(svg.getAttribute("height"))
    assert sorted(svg.attributes.keys()) == ["height", "viewBox", "width", "xmlns"]
    assert svg.getAttribute("viewBox") == f"0 0 {width} {height}"
    clip, black, ground, lines = elements(svg)
    greys = read_lines(lines)
    lit = [(y, int(a), int(b)) for y, row in enumerate(greys > 0) for a, b in zip(*runs_of(row))]
    assert clip.tagName == "clipPath" and clip.getAttribute("id") == "lit"
    assert rectangles(elements(clip)[0].getAttribute("d"), 1) == lit
    size = {"width": str(width), "height": str(height)}
    assert black.tagName == "rect" and dict(black.attributes.items()) == size  # with no fill
    assert dict(ground.attributes.items()) == {"clip-path": "url(#lit)"}
    drawn = []
    for path in elements(ground):
        [(y, a, b)] = rectangles(path.getAttribute("d"), 2)
        assert path.getAttribute("fill") == "#" + 3 * f"{round(greys[y, a:b].mean()):02x}"
        drawn.append((y, a, b))
    mixed = [len(set(greys[y, a:b])) > 1 for y, a, b in lit]
    over = [greys[y + 1 : y + 2, a:b].any() for y, a, b in lit]  # pixels below are not black
    assert drawn == [run for run, *needed in zip(lit, mixed, over) if any(needed)]
    return greys


def test_a_pixel_is_the_largest_magnitude_that_it_covers_or_the_entry_that_it_is_in():
    matrix = np.array([[1, -5, 0, 2], [0, 3, 0, 0], [0, 0, 0, -4]])
    assert pool(matrix, 1, 2).tolist() == [[5, 4]]
    assert pool(matrix, 3, 1).tolist() == [[5], [3], [4]]
    assert pool(matrix[:1, :2], 2, 4).tolist() == [[1, 1, 5, 5], [1, 1, 5, 5]]  # a smaller matrix
    assert pool(matrix, 2, 3).tolist() == [[5, 5, 2], [3, 3, 4]]  # 2 by 2 each: some shared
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
    left = [block_pixels(each, ours, height=3, width=8) for each in (block, alone)]
    right = [block_pixels(each, theirs, height=3, width=8) for each in (block, alone)]
    # Each side is as wide as its share of the features, half here, and has greys of its own:
    # its largest magnitude is white, 8 on the left and 11 on the right.
    assert np.array_equal(greys[::-1], np.hstack([shade(np.vstack(left)), shade(np.vstack(right))]))
    assert greys[:, :8].max() == greys[:, 8:].max() == 255
    assert not greys[:6, :8].any() and greys[:6, 8:].any()  # no unit of the circuit: black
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


def test_a_picture_is_an_svg_file_of_lines_for_each_grey_over_a_ground_and_holds_no_image():
    greys = np.random.default_rng(0).integers(0, 256, (5, 7)).astype(np.uint8)
    greys[2, 3:5] = 0  # black within a row
    assert np.array_equal(read_picture(svg(greys)), greys)
    runs = np.zeros((3, 6), np.uint8)
    runs[0, 5], runs[1, 1:4], runs[1, 5], runs[2, 2] = 9, 9, 200, 9
    picture_of_runs = svg(runs)
    assert '<path stroke="#090909" d="M5 0h1m-5 1h3m-2 1h1"/>' in picture_of_runs  # 3 in a row
    assert '<path fill="#090909" d="M1 1h3v2h-3z"/>' in picture_of_runs  # over the pixel below
    assert '<path fill="#090909" d="M5 0h1v2h-1z"/>' in picture_of_runs  # over the 200
    assert picture_of_runs.count("<path fill") == 2  # none under the others: one grey over black
    assert np.array_equal(read_picture(picture_of_runs), runs)
    assert "<path stroke" not in svg(np.zeros((2, 6), np.uint8))  # black: no line
    drawn = read_picture(picture(SPONGE_BLOCKS, width=200, height=300))
    assert np.array_equal(drawn, sheet(SPONGE_BLOCKS, 0, 200, 300))
    assert drawn.shape == (294, 200)  # seven blocks, each 42 pixels high
    two_sides = read_picture(picture([FIRST], trained=1, width=16, height=12))
    assert np.array_equal(two_sides, sheet([FIRST], 1, 16, 12))
    assert read_picture(picture([FIRST])).shape == (768, 384)  # by default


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
