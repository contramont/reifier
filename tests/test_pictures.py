"""Tests of examples/pictures.py: the layout, levels and files of a picture, on small matrices."""

import re
import struct
import xml.dom.minidom
import zlib

import keccak
import numpy as np
import pictures
import pytest

from reifier.tiles import tiles
from reifier.transformer import transformer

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


def elements(node) -> list:
    """The elements in `node`, which must hold no text but white space."""
    assert all(
        child.nodeType != child.TEXT_NODE or not child.data.strip() for child in node.childNodes
    )
    return [child for child in node.childNodes if child.nodeType == child.ELEMENT_NODE]


def read_lines(lines) -> np.ndarray:
    """The greys of the lines of an SVG file of pictures.svg: a path for each grey but black and
    each thickness, of lines across stacks of runs of that grey, which together cover each pixel
    once at most. A stack is as high as it can be: no line goes on where another stops."""
    width, height = (int(lines.parentNode.getAttribute(name)) for name in ("width", "height"))
    assert dict(lines.attributes.items()) == {"fill": "none"}
    greys = np.zeros((height, width), np.uint8)
    found, paths = set(), set()
    for path in elements(lines):
        assert path.tagName == "path" and {"d", "stroke", "transform"} <= set(
            path.attributes.keys()
        )
        assert set(path.attributes.keys()) <= {"d", "stroke", "stroke-width", "transform"}
        grey, high = (
            int(path.getAttribute("stroke")[1:3], 16),
            int(path.getAttribute("stroke-width") or 1),
        )
        assert path.getAttribute("stroke") == "#" + 3 * f"{grey:02x}" and grey > 0
        assert path.getAttribute("transform") == f"translate(0 {high / 2:g})"  # along the middle
        assert path.hasAttribute("stroke-width") == (high > 1) and (grey, high) not in paths
        paths.add((grey, high))
        d = path.getAttribute("d")
        assert re.fullmatch(r"M\d+ \d+h\d+(m-?\d+ \d+h\d+)*", d)  # a line across each stack
        x = y = 0
        for move, right, down, run in re.findall(r"([Mm])(-?\d+) (\d+)h(\d+)", d):
            x, y = (int(right), int(down)) if move == "M" else (x + int(right), y + int(down))
            assert 0 <= x < x + int(run) <= width and y + high <= height
            assert not greys[y : y + high, x : x + int(run)].any()  # no pixel is covered twice
            greys[y : y + high, x : x + int(run)] = grey
            found.add((grey, y, x, x + int(run), high))
            x += int(run)
    tops = {(grey, y, a, b) for grey, y, a, b, _ in found}
    assert not any((grey, y + high, a, b) in tops for grey, y, a, b, high in found)
    return greys


def rectangles(d: str) -> list:
    """(row, start, end, height) of each rectangle of the path `d`, which holds nothing else."""
    found = re.findall(r"M(\d+) (\d+)h(\d+)v(\d+)h-(\d+)z", d)
    assert "".join(f"M{a} {y}h{n}v{high}h-{n}z" for a, y, n, high, _ in found) == d
    return [(int(y), int(a), int(a) + int(n), int(high)) for a, y, n, high, _ in found]


def runs_of(row: np.ndarray) -> list:
    """(start, end) of each run of True in `row`."""
    edges = np.diff(np.concatenate([[0], row.astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def read_picture(text: str) -> np.ndarray:
    """The greys of an SVG file of pictures.svg, which must hold nothing else: no text, no image,
    and no reference from one element to another. Under the lines (see `read_lines`), on black,
    is the ground: for each stack of runs of pixels that are not black, as high as it can be, a
    path in their mean grey of a rectangle across them, then one across each run below them of
    pixels that are not black either, but for a stack of one grey over black."""
    svg = xml.dom.minidom.parseString(text).documentElement
    assert (svg.namespaceURI, svg.tagName) == ("http://www.w3.org/2000/svg", "svg")
    width, height = int(svg.getAttribute("width")), int(svg.getAttribute("height"))
    assert sorted(svg.attributes.keys()) == ["height", "viewBox", "width", "xmlns"]
    assert svg.getAttribute("viewBox") == f"0 0 {width} {height}"
    black, *ground, lines = elements(svg)
    size = {"width": str(width), "height": str(height)}
    assert black.tagName == "rect" and dict(black.attributes.items()) == size  # with no fill
    greys = read_lines(lines)
    lit = greys > 0
    spans = [set(runs_of(row)) for row in lit] + [set()]
    expected = []
    for y in range(height):
        for a, b in sorted(spans[y] - spans[y - 1] if y else spans[y]):
            high = next(h for h in range(1, height - y + 1) if (a, b) not in spans[y + h])
            below = runs_of(lit[y + high : y + high + 1, a:b].any(axis=0))
            if below or len(set(greys[y : y + high, a:b].ravel())) > 1:
                expected.append([(y, a, b, high), *[(y + high, a + c, a + e, 1) for c, e in below]])
    assert len(ground) == len(expected)
    for path, shape in zip(ground, expected):
        assert path.tagName == "path" and sorted(path.attributes.keys()) == ["d", "fill"]
        assert rectangles(path.getAttribute("d")) == shape
        y, a, b, high = shape[0]
        mean = round(greys[y : y + high, a:b].mean())
        assert path.getAttribute("fill") == "#" + 3 * f"{mean:02x}"
    return greys


def test_the_rows_of_a_picture_are_as_few_as_keep_it_as_high_as_it_is_wide_and_divide_them():
    assert [pictures.factor(614400, 1652), pictures.factor(409600, 1652)] == [320, 200]
    assert [pictures.factor(286720, 1100), pictures.factor(573440, 550)] == [256, 1024]
    assert pictures.factor(7, 2) == 1 and pictures.factor(3, 8) == 1


def test_a_unit_is_two_rows_in_each_part_and_a_row_of_the_picture_the_largest_of_a_run():
    rows = [[0, 6], [0, 6], [5, 0], [5, 0], [0, 4], [0, 2], [3, 0], [1, 0]]  # the top row first
    assert np.array_equal(pictures.matrix([wider(BLOCK, 8)])[:, :2], rows)  # 8 rows: 1 to a row
    assert np.array_equal(pictures.matrix([BLOCK]), [[5, 6], [3, 4]])  # 2 rows: 4 to a row
    # 24 rows of 3 blocks, 4 features: 6 to a row, which hold the ends of two parts or blocks.
    found = pictures.matrix([wider(BLOCK, 4)] * 3)
    assert np.array_equal(found[:, :2], [[5, 6], [5, 6], [3, 6], [5, 4]]) and not found[:, 2:].any()
    with pytest.raises(AssertionError, match="the blocks differ"):
        pictures.matrix([BLOCK, CROSSED])


def test_every_weight_is_drawn_and_with_a_trained_model_none_across_the_boundary():
    assert np.array_equal(pictures.matrix([CROSSED]), [[9, 6, 10], [8, 0, 5], [3, 4, 7]])
    # The circuit's two units on the left, the trained model's on the right, twice as high.
    sides = [[0, 6, 10], [5, 0, 10], [0, 4, 5], [3, 0, 3]]
    assert np.array_equal(pictures.matrix([CROSSED], trained=1, units=1), sides)
    five = tuple(np.pad(matrix, ((0, 2), (0, 0))) for matrix in CROSSED[:2]) + (
        np.pad(CROSSED[2], ((0, 0), (0, 2))),
    )
    with pytest.raises(AssertionError, match="no whole number"):  # 3 units of the circuit's to 2
        pictures.matrix([five], trained=1, units=2)


def test_a_column_may_be_several_features_that_divide_each_side_and_shows_the_largest():
    # Features 0 and 1 in a column, 2 and 3 in another, and 4 native rows a row (see above).
    assert np.array_equal(pictures.matrix([wider(BLOCK, 4)], columns=2), [[6, 0], [4, 0]])
    sides = pictures.matrix([wider(CROSSED, 4)], trained=2, units=1, columns=2)
    assert np.array_equal(sides, [[6, 10], [4, 5]])  # 8 native rows: 4 to a row
    with pytest.raises(AssertionError, match="2 features a column do not divide"):
        pictures.matrix([CROSSED], trained=1, units=1, columns=2)


def test_levels_are_zero_for_zero_and_ranges_of_ranks_of_the_whole_picture_up_to_7():
    magnitudes = np.array([[0, 5, 1], [9, 5, np.inf]])  # 4 different magnitudes: 7/4 a rank
    assert np.array_equal(pictures.levels(magnitudes), [[0, 4, 2], [6, 4, 7]])
    assert np.array_equal(pictures.levels(np.arange(8.0)), np.arange(8))
    assert pictures.GREYS.tolist() == [0, 119, 141, 164, 187, 210, 232, 255]


def test_a_png_file_holds_the_levels_as_indices_of_a_palette_of_greys_4_bits_a_pixel():
    level = np.arange(15, dtype=np.uint8).reshape(5, 3) % 8  # an odd width
    data = pictures.png(level)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, at = {}, 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        kind, body = data[at + 4 : at + 8], data[at + 8 : at + 8 + length]
        (crc,) = struct.unpack(">I", data[at + 8 + length : at + 12 + length])
        assert crc == zlib.crc32(kind + body)
        chunks[kind] = body
        at += 12 + length
    assert list(chunks) == [b"IHDR", b"PLTE", b"IDAT", b"IEND"]
    assert struct.unpack(">IIBBBBB", chunks[b"IHDR"]) == (3, 5, 4, 3, 0, 0, 0)
    assert chunks[b"PLTE"] == bytes(grey for grey in pictures.GREYS for _ in "rgb")
    raw = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(5, 3)
    assert not raw[:, 0].any()  # no filter on any row
    nibbles = np.stack([raw[:, 1:] >> 4, raw[:, 1:] & 15], axis=2).reshape(5, 4)
    assert np.array_equal(nibbles[:, :3], level) and not nibbles[:, 3].any()


def test_an_svg_file_has_lines_for_each_grey_over_a_ground_a_square_a_pixel_and_no_image():
    greys = np.random.default_rng(0).integers(0, 256, (5, 7)).astype(np.uint8)
    greys[2, 3:5] = 0  # black within a row
    assert np.array_equal(read_picture(pictures.svg(greys)), greys)
    runs = np.zeros((3, 6), np.uint8)
    runs[0, 5], runs[1, 1:4], runs[1, 5], runs[2, 2] = 9, 9, 200, 9
    picture_of_runs = pictures.svg(runs)
    line = '<path stroke="#090909" transform="translate(0 0.5)" d="M5 0h1m-5 1h3m-2 1h1"/>'
    assert line in picture_of_runs  # a run of three is a line
    assert '<path fill="#090909" d="M1 1h3v1h-3zM2 2h1v1h-1z"/>' in picture_of_runs  # and below
    assert '<path fill="#686868" d="M5 0h1v2h-1z"/>' in picture_of_runs  # the 9 over the 200
    assert picture_of_runs.count("<path fill") == 2  # none under the others: one grey over black
    assert np.array_equal(read_picture(picture_of_runs), runs)
    assert "<path stroke" not in pictures.svg(np.zeros((2, 6), np.uint8))  # black: no line
    stacked = np.zeros((4, 6), np.uint8)
    stacked[0:3, 1:4], stacked[1:3, 4] = 9, 7
    picture_of_stacks = pictures.svg(stacked)  # the run of three 9s in three rows is one line
    thick = '<path stroke="#090909" stroke-width="3" transform="translate(0 1.5)" d="M1 0h3"/>'
    assert thick in picture_of_stacks
    assert '<path fill="#090909" d="M1 0h3v1h-3zM1 1h3v1h-3z"/>' in picture_of_stacks
    assert '<path fill="#080808" d="M1 1h4v2h-4z"/>' in picture_of_stacks  # 8.5 on two rows
    assert np.array_equal(read_picture(picture_of_stacks), stacked)


def test_the_picture_of_the_sponge_in_tiles_is_its_levels_in_greys():
    sponge = transformer(keccak.circuit(), keccak.CODES, tiles)  # each block is one tile
    most = max(len(block.w_gate) for block in sponge.blocks)  # the blocks get as many units
    blocks = [
        (np.pad(b.w_gate, ((0, most - len(b.w_gate)), (0, 0))),
         np.pad(b.w_value, ((0, most - len(b.w_value)), (0, 0))),
         np.pad(b.w_out, ((0, 0), (0, most - len(b.w_gate)))))
        for b in sponge.blocks
    ]  # fmt: skip
    level = pictures.levels(pictures.matrix(blocks))
    assert level.shape[0] >= level.shape[1] and level.max() == 7 and (level == 0).any()
    assert np.array_equal(read_picture(pictures.svg(pictures.GREYS[level])), pictures.GREYS[level])
