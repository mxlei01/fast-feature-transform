"""Runtime boundaries: direct training output, error reporting, output directories, and concurrency."""

import itertools
import json
import pickle
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fast_feature_transform import (
    CountEncoder,
    EngineError,
    HelmertEncoder,
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    Pipeline,
    RankHotEncoder,
    Select,
    StandardScaler,
    parquet_to_memmap,
)


def _fit(tmp_path: Path, table: pa.Table, steps: list[Any], *, threads: int = 4) -> Pipeline:
    path = tmp_path / "fit.parquet"
    pq.write_table(table, path, row_group_size=2)
    return Pipeline(steps).fit([path], threads=threads)


def test_vocab_size_does_not_materialize_state(tmp_path: Path) -> None:
    table = pa.table({"key": ["b", "a", "b"]})
    pipeline = _fit(tmp_path, table, [("encode", LabelEncoder(columns=["key"]))])
    encoder = pipeline["encode"]
    assert isinstance(encoder, LabelEncoder)
    assert encoder._state_cache is None
    assert encoder.vocab_size("key") == 3
    assert encoder._state_cache is None
    restored = pickle.loads(pickle.dumps(pipeline))
    restored_encoder = restored["encode"]
    assert isinstance(restored_encoder, LabelEncoder)
    assert restored_encoder.vocab_size("key") == 3
    assert restored_encoder._state_cache is None
    with pytest.raises(KeyError, match="absent"):
        encoder.vocab_size("absent")


def test_vocab_size_follows_a_refit_and_survives_a_pickle(tmp_path: Path) -> None:
    source = tmp_path / "source.parquet"
    pq.write_table(pa.table({"key": ["a", "b"], "other": ["a", "a"]}), source)
    encoder = LabelEncoder().fit([source])
    assert encoder.vocab_size("key") == 3
    assert encoder.vocab_size("other") == 2
    assert encoder._state_cache is None
    restored = pickle.loads(pickle.dumps(encoder))
    assert restored.vocab_size("key") == 3
    pq.write_table(pa.table({"key": ["c"], "other": ["c"]}), source)
    encoder.fit([source])
    assert encoder.vocab_size("key") == 2
    assert encoder._state_cache is None
    assert restored.vocab_size("key") == 3


@pytest.mark.parametrize("column", [None, 0, ("key",), "\ud800", [], {}])
def test_vocab_size_preserves_dictionary_key_errors(tmp_path: Path, column: Any) -> None:
    encoder = LabelEncoder(columns=["key"])
    with pytest.raises(RuntimeError, match="not fitted"):
        encoder.vocab_size(column)
    pipeline = _fit(tmp_path, pa.table({"key": ["a", "b"]}), [("encode", encoder)])
    assert pipeline["encode"] is encoder
    error = TypeError if isinstance(column, (list, dict)) else KeyError
    with pytest.raises(error):
        encoder.vocab_size(column)


@pytest.mark.parametrize("threads", [1, 4])
def test_direct_memmap_matches_parquet_round_trip_bytes(tmp_path: Path, threads: int) -> None:
    table = pa.table(
        {
            "z": ["b", "a", "b", "c", "a"],
            "x": [-0.0, 0.0, 1.25, -2.5, 3.75],
            "flag": [True, False, True, True, False],
        }
    )
    pipeline = _fit(
        tmp_path,
        table,
        [
            ("encode", LabelEncoder(columns=["z"])),
            ("scale", StandardScaler(columns=["x"], with_mean=False)),
        ],
        threads=threads,
    )
    source = [tmp_path / "fit.parquet"]
    parts = pipeline.transform_parquet(source, output_dir=tmp_path / "parts")
    reference = parquet_to_memmap(parts, output_dir=tmp_path / "reference", threads=threads)
    direct = pipeline.transform_memmap(source, output_dir=tmp_path / "direct")
    assert json.loads(direct.read_text()) == json.loads(reference.read_text())
    assert (direct.parent / "data.mmap").read_bytes() == (reference.parent / "data.mmap").read_bytes()


def test_parts_holding_a_vector_convert_to_the_direct_memmap(tmp_path: Path) -> None:
    # Parquet stores a fixed-size list as a plain list, so the parts read back
    # as list<int16>; their footers still show two values a row, which makes
    # the column a two-element field again.
    table = pa.table({"vector": pa.array([[1, 2], [3, 4], [5, 6]], pa.list_(pa.int16(), 2))})
    pipeline = _fit(tmp_path, table, [("select", Select(columns=["vector"]))])
    source = [tmp_path / "fit.parquet"]
    parts = pipeline.transform_parquet(source, output_dir=tmp_path / "parts")
    assert pq.read_schema(parts[0]).field("vector").type == pa.list_(pa.int16())
    reference = parquet_to_memmap(parts, output_dir=tmp_path / "reference")
    direct = pipeline.transform_memmap(source, output_dir=tmp_path / "direct")
    assert json.loads(direct.read_text()) == json.loads(reference.read_text())
    assert (direct.parent / "data.mmap").read_bytes() == (reference.parent / "data.mmap").read_bytes()


def test_direct_memmap_failure_preserves_previous_output(tmp_path: Path) -> None:
    pipeline = _fit(tmp_path, pa.table({"x": [1.0, 2.0, 3.0]}), [("scale", StandardScaler(columns=["x"]))])
    directory = tmp_path / "direct"
    index = pipeline.transform_memmap([tmp_path / "fit.parquet"], output_dir=directory)
    previous = (index.read_bytes(), (directory / "data.mmap").read_bytes())
    bad = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"x": [None, 2.0, 3.0]}), bad, row_group_size=1)
    with pytest.raises(EngineError, match="cannot hold nulls"):
        pipeline.transform_memmap([bad], output_dir=directory)
    assert (index.read_bytes(), (directory / "data.mmap").read_bytes()) == previous
    assert not list(directory.glob("*.tmp"))


@pytest.mark.parametrize("row_group_size", [None, 2])
def test_dictionary_keys_nulls_and_signed_zeros_match_records(tmp_path: Path, row_group_size: int | None) -> None:
    fit = pa.table({"x": [-2.0, -1.0, 1.0, 2.0], "y": [-2.0, -1.0, 1.0, 2.0], "key": ["a", "b", "a", "b"]})
    pipeline = _fit(
        tmp_path,
        fit,
        [
            ("encode", LabelEncoder(columns=["key"])),
            # y is only divided, which keeps the sign of a zero; MinMaxScaler's offset would erase it from x.
            ("scale", StandardScaler(columns=["x", "y"], with_mean=False)),
            ("range", MinMaxScaler(columns=["x"], clip=True)),
        ],
    )
    values = np.array([99.0, -0.0, 0.0, np.nextafter(0.0, 1.0), -3.0, 3.0, 88.0])
    x = pa.array(values, mask=np.array([False, False, False, False, True, False, False])).slice(1, 5)
    keys = pa.array(["unused", "a", "new", None, "b", "a", "unused"]).dictionary_encode().slice(1, 5)
    table = pa.table({"x": x, "y": x, "key": keys})
    expected = [pipeline.transform_dict(row) for row in table.to_pylist()]
    source = tmp_path / "input.parquet"
    pq.write_table(table, source, row_group_size=row_group_size)  # the engine reads "key" back as a dictionary
    result = pq.read_table(pipeline.transform_parquet([source], output_dir=tmp_path / "out"))
    assert result.to_pylist() == expected
    for column in ("x", "y"):
        valid = [i for i, row in enumerate(expected) if row[column] is not None]
        expected_bits = np.array([expected[i][column] for i in valid], dtype=np.float64).view(np.uint64)
        got_bits = np.array([result[column][i].as_py() for i in valid], dtype=np.float64).view(np.uint64)
        np.testing.assert_array_equal(got_bits, expected_bits)
    assert np.signbit(result["y"][0].as_py())  # also fails if both paths lose the sign the same way


def test_one_handle_supports_concurrent_parquet_transforms(tmp_path: Path) -> None:
    table = pa.table({"x": np.arange(128, dtype=np.float64) / 16}).slice(3, 117)
    pipeline = _fit(
        tmp_path,
        table,
        [
            ("scale", StandardScaler(columns=["x"])),
            ("range", MinMaxScaler(columns=["x"])),
        ],
    )
    source = [tmp_path / "fit.parquet"]
    expected = pq.read_table(pipeline.transform_parquet(source, output_dir=tmp_path / "expected"))
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda run: pq.read_table(pipeline.transform_parquet(source, output_dir=tmp_path / f"out-{run}")),
                range(16),
            )
        )
    assert all(result.equals(expected) for result in results)


# REGRESSION: with several threads, the first failing row group in source
# order decides the error, as with one thread, even when it fails last: here
# one large group whose only null comes at its end, ahead of small groups that
# fail on their first row. Whichever row group failed first used to decide it.
def test_parquet_transform_reports_the_first_failing_row_group(tmp_path: Path) -> None:
    pq.write_table(pa.table({"c": ["a", "b"], "d": ["x", "y"]}), tmp_path / "fit.parquet")
    first, later = tmp_path / "first.parquet", tmp_path / "later.parquet"
    rows = 300_000
    pq.write_table(pa.table({"c": ["a"] * (rows - 1) + [None], "d": ["x"] * rows}), first, row_group_size=rows)
    pq.write_table(pa.table({"c": ["a"] * 4000, "d": ["zz"] * 4000}), later, row_group_size=250)
    model = OneHotEncoder(columns=["c", "d"], handle_unknown="error", handle_missing="error")
    model.fit([tmp_path / "fit.parquet"], threads=4)
    for _ in range(5):
        with pytest.raises(EngineError, match="column 'c' has a null"):
            model.transform_parquet([first, later], output_dir=tmp_path / "out")


# A generated name holding a NUL byte must stay whole: 'c_\x00x' cut at the NUL
# would become 'c_', a duplicate of the empty category's column.
@pytest.mark.parametrize("encoder", [OneHotEncoder, RankHotEncoder])
def test_generated_names_that_hold_a_nul_byte_stay_whole(tmp_path: Path, encoder: Any) -> None:
    categories = ["", "\x00x", "y"]
    pq.write_table(pa.table({"c": categories}), tmp_path / "fit.parquet")
    model = encoder(columns=["c"], use_cat_names=True).fit([tmp_path / "fit.parquet"])
    expected = ["c_", "c_\x00x", "c_y"]
    assert list(model.transform_dict({"c": "y"})) == expected
    (part,) = model.transform_parquet([tmp_path / "fit.parquet"], output_dir=tmp_path / "out")
    assert pq.read_table(part).column_names == expected


# An input column's name holding a NUL byte must stay whole: "c\x00x" cut at the
# NUL would become "c", so a pipeline over "c" would read it, one fitted on
# "c\x00x" would refuse it, and the two names together would collide.
def test_input_names_that_hold_a_nul_byte_stay_whole(tmp_path: Path) -> None:
    pq.write_table(pa.table({"c": ["a", "b"], "c\x00x": ["b", "a"]}), tmp_path / "fit.parquet")
    model = OrdinalEncoder(columns=["c", "c\x00x"]).fit([tmp_path / "fit.parquet"])
    table = pa.table({"c": ["a", "b"], "c\x00x": ["a", "b"]})
    pq.write_table(table, tmp_path / "input.parquet")
    expected = [model.transform_dict(row) for row in table.to_pylist()]
    parts = model.transform_parquet([tmp_path / "input.parquet"], output_dir=tmp_path / "out")
    assert pq.read_table(parts).to_pylist() == expected
    only_c = OrdinalEncoder(columns=["c"]).fit([tmp_path / "fit.parquet"])
    pq.write_table(pa.table({"c\x00x": ["b"]}), tmp_path / "nul-only.parquet")
    with pytest.raises(EngineError, match="column 'c' not found in input"):
        only_c.transform_parquet([tmp_path / "nul-only.parquet"], output_dir=tmp_path / "refused")


# REGRESSION: a pipeline that emits no columns used to fail transform_parquet
# only at its first part file, after transforming, and transform_memmap with a
# message about its input.
def test_file_transforms_refuse_a_result_without_columns_up_front(tmp_path: Path) -> None:
    pq.write_table(pa.table({"c": ["a", "a", "a"]}), tmp_path / "one.parquet")
    model = HelmertEncoder(columns=["c"]).fit([tmp_path / "one.parquet"])
    assert model.transform_dict({"c": "a"}) == {}
    out = tmp_path / "out"
    out.mkdir()
    (out / "part-00000.parquet").write_bytes(b"left alone")
    with pytest.raises(EngineError, match="emits no columns, so its rows cannot be written to Parquet"):
        model.transform_parquet([tmp_path / "one.parquet"], output_dir=out)
    assert (out / "part-00000.parquet").read_bytes() == b"left alone"
    with pytest.raises(EngineError, match="emits no columns, and a memmap record needs at least one field"):
        model.transform_memmap([tmp_path / "one.parquet"], output_dir=tmp_path / "memmap")
    # Without rows there is nothing to lose: Parquet still writes the empty part,
    # while a memmap needs a field whatever the row count.
    pq.write_table(pa.table({"c": pa.array([], pa.string())}), tmp_path / "empty.parquet")
    (part,) = model.transform_parquet([tmp_path / "empty.parquet"], output_dir=tmp_path / "empty-out")
    assert (pq.read_metadata(part).num_columns, pq.read_metadata(part).num_rows) == (0, 0)
    with pytest.raises(EngineError, match="emits no columns, and a memmap record needs at least one field"):
        model.transform_memmap([tmp_path / "empty.parquet"], output_dir=tmp_path / "empty-memmap")


# REGRESSION: Arrow's Parquet reader decodes dictionary indices without
# checking them against the dictionary, so a corrupt file used to crash fits
# and transforms, or encode rows as unseen. Here rows 16 on point one past a
# three-entry dictionary, written into an uncompressed data page.
@pytest.mark.parametrize("encoder", [OrdinalEncoder, CountEncoder])
def test_parquet_dictionary_indices_outside_the_dictionary_are_refused(tmp_path: Path, encoder: Any) -> None:
    clean, corrupt = tmp_path / "clean.parquet", tmp_path / "corrupt.parquet"
    table = pa.table({"c": (["a"] * 16 + ["b"] * 16 + ["c"] * 16) * 2})
    pq.write_table(table, clean, compression="NONE", write_statistics=False, data_page_version="1.0")
    # Bit width 2, then runs of 16 (header 0x20) of the indices 0, 1, 2, 0, 1, 2;
    # rewritten as 16 rows of index 0, then 80 of index 3.
    runs = bytes([0x02, 0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0x20, 0x00, 0x20, 0x01, 0x20, 0x02])
    data = clean.read_bytes()
    assert data.count(runs) == 1
    corrupt.write_bytes(data.replace(runs, bytes([0x02, 0x20, 0x00, 0xA0, 0x01, 0x03]) + runs[6:]))
    message = "column 'c' has a dictionary index outside its dictionary"
    with pytest.raises(EngineError, match=message):
        encoder(columns=["c"]).fit([corrupt])
    model = encoder(columns=["c"]).fit([clean])
    with pytest.raises(EngineError, match=message):
        model.transform_parquet([corrupt], output_dir=tmp_path / "out")
    with pytest.raises(EngineError, match=message):
        model.transform_memmap([corrupt], output_dir=tmp_path / "memmap")


_NESTED_ENTRIES = ["aa", "bb", *(f"c{i}" for i in range(10)), "zz"]


def _nested_strings(kind: str) -> tuple[pa.Array, int]:
    """A column of `kind` whose strings use all 13 of _NESTED_ENTRIES, with nulls among them and among its rows.

    A map's keys and rows hold no null.

    Args:
        kind: "list", "large_list", "fixed_size_list", "struct", "struct of a required string", "map keys", "map values",
            "list of structs" or "fixed_size_list of structs".

    Returns:
        The column, and the number of the Parquet leaf that holds the strings.
    """
    words = [_NESTED_ENTRIES[i % 13] for i in range(195)]
    strings = pa.array([None if i % 7 == 3 else word for i, word in enumerate(words)])
    offsets = pa.array(range(0, 196, 3), pa.int32())
    rows = pa.array([row % 5 == 2 for row in range(65)])
    records = pa.StructArray.from_arrays(
        [strings, pa.array(range(195))], ["name", "n"], mask=pa.array([row % 11 == 5 for row in range(195)])
    )
    if kind == "list":
        return pa.ListArray.from_arrays(offsets, strings, mask=rows), 0
    if kind == "large_list":
        return pa.LargeListArray.from_arrays(offsets.cast(pa.int64()), strings, mask=rows), 0
    if kind == "fixed_size_list":
        return pa.FixedSizeListArray.from_arrays(strings, 3, mask=rows), 0
    if kind == "struct":
        return records, 0
    if kind == "struct of a required string":
        required = pa.field("name", pa.string(), nullable=False)
        return pa.StructArray.from_arrays([pa.array(words)], fields=[required], mask=records.is_null()), 0
    if kind == "list of structs":
        return pa.ListArray.from_arrays(offsets, records, mask=rows), 0
    if kind == "fixed_size_list of structs":
        return pa.FixedSizeListArray.from_arrays(records, 3, mask=rows), 0
    return pa.MapArray.from_arrays(offsets, pa.array(words), strings), 0 if kind == "map keys" else 1


@pytest.mark.parametrize("nullable", [True, False], ids=["may be null", "required"])
def test_a_field_is_checked_also_where_another_field_says_that_the_struct_is_null(
    tmp_path: Path, *, nullable: bool
) -> None:
    # Arrow takes the nulls of a struct from one of its fields. In this corrupt
    # file the levels of "n" say that the struct is null in every row, and
    # "name" holds a string in each, the last of them past the dictionary.
    # Unchecked, that index ended the process in the statistics of the part.
    kind: pa.DataType = pa.struct([("n", pa.int64()), pa.field("name", pa.string(), nullable=nullable)])
    rows: list[dict[str, Any]] = [{"n": i, "name": _NESTED_ENTRIES[i % 13]} for i in range(52)]
    clean, corrupt = tmp_path / "clean.parquet", tmp_path / "corrupt.parquet"
    pq.write_table(pa.table({"c": pa.array(rows, kind)}), clean, compression="NONE", write_statistics=False)
    n, name = (pq.read_metadata(clean).row_group(0).column(leaf) for leaf in range(2))
    data: bytearray = bytearray(clean.read_bytes())
    # A run of 52 rows (header 104) at level 2, a value, becomes one at level 0.
    levels: int = data.index(bytes([2, 0, 0, 0, 104, 2]), n.data_page_offset, name.dictionary_page_offset)
    data[levels + 5] = 0
    # The dictionary page declares 12 entries instead of 13, as below.
    entries: int = data.index(b"\x4c\x15\x1a", name.dictionary_page_offset, name.data_page_offset)
    data[entries + 2] = 24
    corrupt.write_bytes(bytes(data))
    model: Select = Select(["c"]).fit([clean])
    message: str = re.escape(
        f"{corrupt}: failed to read row group 0: column 'c' has a dictionary index outside its dictionary: "
        "Index 12 out of bounds"
    )
    with pytest.raises(EngineError, match=message):
        model.transform_parquet([corrupt], output_dir=tmp_path / "out")


# REGRESSION: strings inside a list, large list, struct or map are read as a
# dictionary in a child array, and their indices are checked as a top-level
# column's are; strings inside a fixed-size list are read plain, Arrow's
# decoder checks their indices, and the column it fails on is named. A file
# whose nested indices lay outside the dictionary used to crash
# transform_parquet, or, inside a fixed-size list with null rows, to pass
# through with wrong values. Here the dictionary page of the strings declares
# 12 entries instead of 13, so the rows that use the last one point past the
# dictionary the reader keeps.
@pytest.mark.parametrize(
    "kind",
    [
        "list",
        "large_list",
        "fixed_size_list",
        "struct",
        "struct of a required string",
        "map keys",
        "map values",
        "list of structs",
        "fixed_size_list of structs",
    ],
)
def test_parquet_dictionary_indices_outside_a_nested_dictionary_are_refused(tmp_path: Path, kind: str) -> None:
    column, leaf = _nested_strings(kind)
    table = pa.table({"c": column, "x": pa.array([float(row) for row in range(len(column))])})
    clean, corrupt = tmp_path / "clean.parquet", tmp_path / "corrupt.parquet"
    pq.write_table(table, clean, compression="NONE", write_statistics=False)
    chunk = pq.ParquetFile(clean).metadata.row_group(0).column(leaf)
    # In Thrift's compact encoding the dictionary page header (field 7 of the
    # page header, a struct: 0x4C) opens with num_values (field 1, an i32:
    # 0x15) as a zigzag varint: 13 is the byte 26, 12 the byte 24.
    pages = slice(chunk.dictionary_page_offset, chunk.data_page_offset)
    data = bytearray(clean.read_bytes())
    assert bytes(data[pages]).count(b"\x4c\x15\x1a") == 1
    data[pages.start + bytes(data[pages]).index(b"\x4c\x15\x1a") + 2] = 24
    corrupt.write_bytes(bytes(data))
    with pytest.raises(pa.ArrowInvalid, match="Index not in dictionary bounds"):
        pq.read_table(corrupt)

    model = Pipeline([("s", StandardScaler(columns=["x"]))]).fit([clean])
    (part,) = model.transform_parquet([clean], output_dir=tmp_path / "clean-out")
    assert pq.read_table(part).column("c").to_pylist() == table.column("c").to_pylist()
    # Of strings read plain, Arrow's decoder refuses the index, and the column
    # that fails on its own is named.
    problem = (
        "column 'c' cannot be decoded: Invalid: Index not in dictionary bounds"
        if kind.startswith("fixed_size_list")
        else "column 'c' has a dictionary index outside its dictionary: Index 12 out of bounds"
    )
    message = f"{corrupt}: failed to read row group 0: {problem}"
    with pytest.raises(EngineError, match=re.escape(message)):
        model.transform_parquet([corrupt], output_dir=tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []
    # No step takes a nested column, so only a step that keeps it reads it at
    # fit; the memmap writers refuse such a column before reading a row.
    with pytest.raises(EngineError, match=re.escape(message)):
        Pipeline([("keep", Select(["c", "x"])), ("s", StandardScaler(columns=["x"]))]).fit([corrupt])
    with pytest.raises(EngineError, match="which cannot be written to a memmap"):
        model.transform_memmap([corrupt], output_dir=tmp_path / "memmap")
    with pytest.raises(EngineError, match="which cannot be written to a memmap"):
        parquet_to_memmap([corrupt], output_dir=tmp_path / "converted")


def _declare_dictionary_entries(path: Path, leaf: int, count: Callable[[int], int]) -> int:
    """Rewrites the count of entries that the dictionary page of a leaf in row group 0 declares.

    The page's values stay as they are. In Thrift's compact encoding the dictionary page header (field 7 of the page
    header, a struct: 0x4C) opens with num_values (field 1, an i32: 0x15) as a zigzag varint; the new count must take
    as many bytes as the old one.

    Args:
        path: The file, rewritten in place.
        leaf: The number of the Parquet leaf.
        count: Gives the new count from the declared one.

    Returns:
        The count the page declared.
    """
    chunk = pq.ParquetFile(path).metadata.row_group(0).column(leaf)
    data = bytearray(path.read_bytes())
    header = bytes(data[chunk.dictionary_page_offset : chunk.data_page_offset])
    assert header.count(b"\x4c\x15") == 1
    at = chunk.dictionary_page_offset + header.index(b"\x4c\x15") + 2
    zigzag, length = 0, 0
    while True:
        byte = data[at + length]
        zigzag |= (byte & 0x7F) << (7 * length)
        length += 1
        if byte < 0x80:
            break
    declared = zigzag >> 1
    rest, fresh = count(declared) << 1, bytearray()
    while True:
        fresh.append((rest & 0x7F) | (0x80 if rest > 0x7F else 0))
        rest >>= 7
        if not rest:
            break
    assert len(fresh) == length
    data[at : at + length] = fresh
    path.write_bytes(bytes(data))
    return declared


def _falling_back_column(kind: str) -> tuple[pa.Array, int, dict[str, Any]]:
    """A column whose strings fill a dictionary page and then go on in plain pages.

    Args:
        kind: "string", "binary", "list", "struct", "map values", "long page" or "later page".

    Returns:
        The column; the number of the Parquet leaf that holds the strings; and the options for pq.write_table.
    """
    if kind == "long page":
        # 5,000 rows of 40 values, and 1,000 values each its own: the writer
        # gives the dictionary up after the first batch of 1,024 rows that
        # passes 600 bytes, so one page of indices holds more than 5,000 rows
        # and the page's last entry is used past its first 1,024.
        words = [f"c{row % 40:02d}" for row in range(5000)] + [f"u{row:04d}" for row in range(1000)]
        return pa.array(words), 0, {"dictionary_pagesize_limit": 600}
    if kind == "later page":
        # 2,049 rows of 39 short values, a long value that takes the dictionary
        # past 300 bytes, and values each its own: the page's last entry, the
        # long value, is used only in the last row of the last of several pages
        # of indices.
        words = [f"c{row % 39}" for row in range(2049)] + ["x" * 60] + [f"u{row:04d}" for row in range(950)]
        return pa.array(words), 0, {"dictionary_pagesize_limit": 300, "write_batch_size": 50, "data_page_size": 400}
    # 3,000 values, each its own, every seventh one null. Looked at every 50
    # values, the 300-byte limit is passed by the first 50, so each row group's
    # page holds those, pages of indices their rows, and plain pages the rest.
    options = {"dictionary_pagesize_limit": 300, "write_batch_size": 50, "data_page_size": 400, "row_group_size": 1000}
    words = [None if row % 7 == 3 else f"u{row:04d}" for row in range(3000)]
    strings = pa.array(words)
    offsets = pa.array(range(0, 3001, 3), pa.int32())
    if kind == "string":
        return strings, 0, options
    if kind == "binary":
        return strings.cast(pa.binary()), 0, options
    if kind == "list":
        return pa.ListArray.from_arrays(offsets, strings), 0, options
    if kind == "struct":
        return pa.StructArray.from_arrays([strings, pa.array(range(3000))], ["name", "n"]), 0, options
    return pa.MapArray.from_arrays(offsets, pa.array([f"k{row:04d}" for row in range(3000)]), strings), 1, options


# REGRESSION: an index at or past the count of a dictionary page is refused in
# a chunk that falls back to plain pages after it. Arrow's reader of strings as
# a dictionary appends the plain pages' values to the batch's dictionary, so
# such an index used to name one of them, and the row was read as that value
# without an error, at the top level and nested alike. Here the dictionary page
# declares one entry fewer than it holds, so the rows that use its last entry
# point one past the page.
@pytest.mark.parametrize("pages", [("1.0", "NONE"), ("2.0", "SNAPPY"), ("1.0", "ZSTD")], ids=str)
@pytest.mark.parametrize("kind", ["string", "binary", "list", "struct", "map values", "long page", "later page"])
def test_parquet_index_past_a_dictionary_page_that_plain_pages_follow_is_refused(
    tmp_path: Path, kind: str, pages: tuple[str, str]
) -> None:
    column, leaf, options = _falling_back_column(kind)
    table = pa.table({"c": column, "x": np.arange(float(len(column)))})
    clean, corrupt = tmp_path / "clean.parquet", tmp_path / "corrupt.parquet"
    version, compression = pages
    pq.write_table(table, clean, data_page_version=version, compression=compression, **options)
    corrupt.write_bytes(clean.read_bytes())
    entries = _declare_dictionary_entries(corrupt, leaf, lambda declared: declared - 1)
    # The page holds fewer than a fifth of the chunk's values: plain pages hold the rest.
    assert 1 < entries < 200
    with pytest.raises(pa.ArrowInvalid, match="Index not in dictionary bounds"):
        pq.read_table(corrupt)

    message = (
        f"{corrupt}: failed to read row group 0: column 'c' has a dictionary index outside its dictionary: "
        f"Index {entries - 1} out of bounds"
    )
    for threads in (1, 4):
        model = Pipeline([("s", StandardScaler(columns=["x"]))]).fit([clean], threads=threads)
        parts = model.transform_parquet([clean], output_dir=tmp_path / f"clean-{threads}")
        assert pq.read_table(parts).column("c").to_pylist() == table.column("c").to_pylist()
        with pytest.raises(EngineError, match=re.escape(message)):
            model.transform_parquet([corrupt], output_dir=tmp_path / f"out-{threads}")
        assert list((tmp_path / f"out-{threads}").iterdir()) == []
        keep = Pipeline([("keep", Select(["c", "x"])), ("s", StandardScaler(columns=["x"]))])
        with pytest.raises(EngineError, match=re.escape(message)):
            keep.fit([corrupt], threads=threads)
        if kind not in ("string", "long page"):
            continue
        with pytest.raises(EngineError, match=re.escape(message)):
            OrdinalEncoder(columns=["c"]).fit([corrupt], threads=threads)
        encoder = CountEncoder(columns=["c"]).fit([clean], threads=threads)
        with pytest.raises(EngineError, match=re.escape(message)):
            encoder.transform_memmap([corrupt], output_dir=tmp_path / f"memmap-{threads}")


def _thrift_struct(data: bytes, at: int) -> tuple[dict[int, Any], int]:
    """Reads a struct of Thrift's compact encoding with the kinds of fields that a page header holds.

    Args:
        data: The bytes that hold the struct.
        at: Where the struct starts.

    Returns:
        Its fields by number, each an integer, a bool, bytes or a struct; and where the struct ends.
    """
    fields: dict[int, Any] = {}
    number = 0
    while data[at]:
        kind, delta = data[at] & 0x0F, data[at] >> 4
        assert delta, "a field number that is not a step from the last"
        number += delta
        at += 1
        if kind in (1, 2):
            fields[number] = kind == 1
            continue
        if kind == 12:
            fields[number], at = _thrift_struct(data, at)
            continue
        assert kind in (5, 6, 8), f"a field of kind {kind}"
        value, shift = 0, 0
        while True:
            value |= (data[at] & 0x7F) << shift
            shift += 7
            at += 1
            if data[at - 1] < 0x80:
                break
        if kind == 8:
            fields[number], at = data[at : at + value], at + value
        else:
            fields[number] = (value >> 1) ^ -(value & 1)
    return fields, at + 1


def _plain_pages_first(path: Path) -> None:
    """Moves the plain data pages of the chunk of row group 0 and leaf 0 in front of its pages of dictionary indices.

    Parquet allows any order of a chunk's data pages, though no writer here changes it.

    Args:
        path: The file, a pyarrow one of data pages v2, rewritten in place.
    """
    chunk = pq.ParquetFile(path).metadata.row_group(0).column(0)
    data = path.read_bytes()
    start, end = chunk.dictionary_page_offset, chunk.dictionary_page_offset + chunk.total_compressed_size
    pages, at = [], start
    while at < end:
        header, body = _thrift_struct(data, at)
        pages.append((header, data[at : body + header[3]]))
        at = body + header[3]
    assert at == end
    # The page type (field 1) is 2 for a dictionary page and 3 for a data page
    # v2, whose header (field 8) states the encoding in field 4: 0 is PLAIN.
    assert [header[1] for header, _ in pages[:1]] == [2]
    data_pages = pages[1:]
    assert {header[1] for header, _ in data_pages} == {3}
    plain = [page for header, page in data_pages if header[8][4] == 0]
    indexed = [page for header, page in data_pages if header[8][4] != 0]
    assert plain
    assert indexed
    path.write_bytes(data[:start] + pages[0][1] + b"".join(plain + indexed) + data[end:])


# REGRESSION: an index at or past the count of a dictionary page is refused
# before a batch holds it, in a page of indices that follows a plain page and
# whose indices end before its values do. Arrow's reader hands on each batch
# whose indices it decoded before that end, with the plain pages' values in
# the batch's dictionary, and refuses the page only at the end. The check of
# such a page used to leave unchecked the step of up to 1,024 indices that met
# the end, so the batch of rows 0 to 65,535 went on to the steps with a plain
# value in the place of such an index, and the call failed only later, with
# Arrow's error. Here the last pages of indices, data pages v2, are moved
# behind the plain pages, and the one that then holds row 65,536 gets indices
# that end after it, with row 65,530 at the dictionary page's count, 31, or
# without such an index, when Arrow's reader refuses the page.
@pytest.mark.parametrize("damaged", [True, False], ids=["index past the page", "no index past the page"])
def test_parquet_index_before_the_early_end_of_a_page_of_indices_is_refused(tmp_path: Path, damaged: bool) -> None:
    # 68,000 values drawn from 30 by a hash of their position, 60 of 300
    # bytes, which take the dictionary past its limit of 300 bytes, then
    # values each its own: the dictionary page holds 31 values.
    words = [f"c{(row * 0x9E3779B97F4A7C15 % 2**64 >> 58) % 30}" for row in range(68000)]
    words += ["x" * 300] * 60 + [f"u{row:05d}" for row in range(68060, 70000)]
    table = pa.table({"c": words, "x": np.arange(70000.0)})
    clean, path = tmp_path / "clean.parquet", tmp_path / "short.parquet"
    pq.write_table(
        table,
        clean,
        data_page_version="2.0",
        compression="NONE",
        write_statistics=False,
        dictionary_pagesize_limit=300,
        write_batch_size=50,
        data_page_size=400,
    )
    chunk = pq.ParquetFile(clean).metadata.row_group(0).column(0)
    data = clean.read_bytes()
    start, end = chunk.dictionary_page_offset, chunk.dictionary_page_offset + chunk.total_compressed_size
    pages, at = [], start
    while at < end:
        header, body = _thrift_struct(data, at)
        pages.append((header, at, body, body + header[3]))
        at = body + header[3]
    assert at == end
    # A dictionary page (type 2), then data pages v2 (type 3), whose header
    # states their rows in field 3 of its field 8, and their encoding in field
    # 4: 0 is PLAIN. The pages of indices come first.
    assert [page[0][1] for page in pages] == [2] + [3] * (len(pages) - 1)
    data_pages = pages[1:]
    rows = [header[8][3] for header, *_ in data_pages]
    indexed = sum(header[8][4] != 0 for header, *_ in data_pages)
    assert [header[8][4] != 0 for header, *_ in data_pages] == [True] * indexed + [False] * (len(data_pages) - indexed)
    # The last pages of indices, from one that starts at row 65,000 or before,
    # go behind the plain pages; the one that then holds row 65,536 is cut.
    first_moved = indexed - 1
    while sum(rows[first_moved:indexed]) < 70000 - 65000:
        first_moved -= 1
    order = [*range(first_moved), *range(indexed, len(data_pages)), *range(first_moved, indexed)]
    row = 0
    for target in order:
        if row + rows[target] > 65536:
            break
        row += rows[target]
    assert first_moved <= target < indexed
    assert row < 65530
    header, _, body, stop = data_pages[target]
    # The page's indices follow its levels: their bit width, then runs. The
    # first `kept` become one bit-packed run, whose header states their groups
    # of 8, followed by the header of a run of no values, where decoding stops.
    # An index is the place of its value in the dictionary page, which holds
    # the values in the order they first come.
    entries = [*dict.fromkeys(words[:68060])]
    assert pq.read_table(clean, read_dictionary=["c"]).column("c").chunk(0).dictionary.to_pylist()[:31] == entries
    levels = header[8][5] + header[8][6]
    width = data[body + levels]
    assert (len(entries), width) == (31, 5)
    kept = (65536 - row + 7) // 8 * 8
    assert kept < header[8][1]
    assert kept // 8 < 64
    first = sum(rows[:target])
    indices = [entries.index(word) for word in words[first : first + kept]]
    if damaged:
        indices[65530 - row] = 31
    packed = sum(index << (width * i) for i, index in enumerate(indices)).to_bytes(kept * width // 8, "little")
    fresh = bytes([width, (kept // 8) << 1 | 1]) + packed + b"\x00"
    assert len(fresh) <= stop - body - levels
    fresh += bytes(stop - body - levels - len(fresh))
    rewritten = {k: data[page[1] : page[3]] for k, page in enumerate(data_pages)}
    rewritten[target] = data[data_pages[target][1] : body + levels] + fresh
    path.write_bytes(data[: pages[1][1]] + b"".join(rewritten[k] for k in order) + data[end:])
    with pytest.raises((OSError, pa.ArrowInvalid)):
        pq.read_table(path)

    problem = (
        "has a dictionary index outside its dictionary: Index 31 out of bounds"
        if damaged
        else "cannot be decoded: IOError: Unexpected end of stream"
    )
    message = f"{path}: failed to read row group 0: column 'c' {problem}"
    model = Pipeline([("s", StandardScaler(columns=["x"]))]).fit([clean], threads=1)
    with pytest.raises(EngineError, match=re.escape(message)):
        model.transform_parquet([path], output_dir=tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []
    with pytest.raises(EngineError, match=re.escape(message)):
        Pipeline([("keep", Select(["c", "x"])), ("s", StandardScaler(columns=["x"]))]).fit([path], threads=1)
    with pytest.raises(EngineError, match=re.escape(message)):
        CountEncoder(columns=["c"]).fit([path], threads=1)


# The indices of a page come after its levels, whose lengths a page of version 2
# states in its header. A length past the page is left to Arrow's reader, which
# refuses it, and the indices are not looked for 100,000,000 bytes on. A page of
# indices that follows a plain page is decoded a second time as it passes, so
# the page here comes before the plain pages and after them.
@pytest.mark.parametrize("position", ["before plain pages", "after plain pages"])
def test_parquet_data_page_v2_whose_levels_state_more_bytes_than_the_page_is_refused(
    tmp_path: Path, position: str
) -> None:
    path = tmp_path / "levels.parquet"
    table = pa.table({"c": [f"u{row}" for row in range(600)]})
    pq.write_table(
        table,
        path,
        data_page_version="2.0",
        compression="NONE",
        write_statistics=False,
        dictionary_pagesize_limit=300,
        write_batch_size=50,
        data_page_size=400,
    )
    data = path.read_bytes()
    # The header of the first data page, a page of indices, ends with the
    # fields of its DataPageHeaderV2 in Thrift's compact encoding: encoding
    # RLE_DICTIONARY (0x15 0x10), the length of the definition levels (0x15, a
    # varint), the length of the repetition levels (0x15 0x00), is_compressed
    # false (0x12) and empty statistics (0x1C 0x00), then the ends of both
    # structs. The repetition length becomes 100,000,000, a zigzag varint of 4
    # bytes, in the place of its old byte and of the two optional fields after it.
    at = data.index(
        b"\x15\x00\x12\x1c\x00\x00\x00", pq.ParquetFile(path).metadata.row_group(0).column(0).data_page_offset
    )
    assert data[at - 4 : at - 1] == b"\x15\x10\x15"
    rest, length = 100_000_000 << 1, bytearray(b"\x15")
    while rest:
        length.append((rest & 0x7F) | (0x80 if rest > 0x7F else 0))
        rest >>= 7
    assert len(length) == 5
    path.write_bytes(data[:at] + bytes(length) + data[at + 5 :])
    if position == "after plain pages":
        _plain_pages_first(path)
    with pytest.raises(OSError, match=re.escape("Data page too small for levels (corrupt header?)")):
        pq.read_table(path)
    message = (
        f"{path}: failed to read row group 0: column 'c' cannot be decoded: IOError: Data page too small for levels "
        "(corrupt header?)"
    )
    with pytest.raises(EngineError, match=re.escape(message)):
        OrdinalEncoder(columns=["c"]).fit([path])
    with pytest.raises(EngineError, match=re.escape(message)):
        Pipeline([("keep", Select(["c"]))]).fit([path]).transform_parquet([path], output_dir=tmp_path / "out")


def _repeating_page_table(layout: str) -> tuple[pa.Table, bytes, bytes, dict[str, Any]]:
    """A table whose string column 'c' is written in a dictionary page, and how to make that page repeat a value.

    Args:
        layout: "last value unused", "last value used", "list" or "plain pages after".

    Returns:
        The table; the value of the page to overwrite and the value, of the same length, to overwrite it with; and
        the options for pq.write_table.
    """
    entries = pa.array(_NESTED_ENTRIES)
    if layout == "plain pages after":
        # 3,000 values, each its own: the 600-byte page holds the first few
        # dozen, and the plain pages that hold the rest add more new values to
        # the reader's dictionary than the page repeats.
        strings = pa.array([f"u{row:04d}" for row in range(3000)])
        options = {"dictionary_pagesize_limit": 600, "write_batch_size": 50, "data_page_size": 400}
        return pa.table({"c": strings, "x": np.arange(3000.0)}), b"u0001", b"u0000", options
    # The 13 entries are written to the page whether a row uses them or not.
    used = 13 if layout == "last value used" else 12
    strings = pa.DictionaryArray.from_arrays(pa.array([i % used for i in range(240)], pa.int32()), entries)
    if layout == "list":
        strings = pa.ListArray.from_arrays(pa.array(range(0, 241, 3), pa.int32()), strings)
    return pa.table({"c": strings, "x": np.arange(float(len(strings)))}), b"bb", b"aa", {}


# REGRESSION: a dictionary page of strings that holds a value twice is an
# EngineError naming the column. Arrow's reader of strings as a dictionary
# keeps each value of a dictionary page once and the indices as they stand,
# so such a page used to shift every value after the repeat. That passed
# without an error while no row used the page's last value, or while plain
# pages after the page added new values, and failed as an index outside the
# dictionary otherwise.
@pytest.mark.parametrize("layout", ["last value unused", "last value used", "list", "plain pages after"])
def test_parquet_dictionary_page_that_repeats_a_value_is_refused(tmp_path: Path, layout: str) -> None:
    table, old, new, options = _repeating_page_table(layout)
    clean, corrupt = tmp_path / "clean.parquet", tmp_path / "corrupt.parquet"
    pq.write_table(table, clean, compression="NONE", write_statistics=False, store_schema=False, **options)
    chunk = pq.ParquetFile(clean).metadata.row_group(0).column(0)
    # A PLAIN value is its length in 4 little-endian bytes, then its bytes.
    page = slice(chunk.dictionary_page_offset, chunk.data_page_offset)
    data = bytearray(clean.read_bytes())
    value = len(old).to_bytes(4, "little") + old
    assert bytes(data[page]).count(value) == 1
    at = page.start + bytes(data[page]).index(value) + 4
    data[at : at + len(new)] = new
    corrupt.write_bytes(bytes(data))
    # pyarrow's plain read looks every index up in the page itself.
    held = pq.read_table(corrupt).column("c").to_pylist()
    assert held != table.column("c").to_pylist()

    model = Pipeline([("s", StandardScaler(columns=["x"]))]).fit([clean])
    (part,) = model.transform_parquet([clean], output_dir=tmp_path / "clean-out")
    assert pq.read_table(part).column("c").to_pylist() == table.column("c").to_pylist()
    message = f"{corrupt}: failed to read row group 0: column 'c' has a dictionary page that repeats a value"
    with pytest.raises(EngineError, match=re.escape(message)):
        model.transform_parquet([corrupt], output_dir=tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []
    with pytest.raises(EngineError, match=re.escape(message)):
        Pipeline([("keep", Select(["c", "x"])), ("s", StandardScaler(columns=["x"]))]).fit([corrupt])
    if layout == "list":
        return
    encoder = OrdinalEncoder(columns=["c"]).fit([clean])
    with pytest.raises(EngineError, match=re.escape(message)):
        encoder.transform_memmap([corrupt], output_dir=tmp_path / "memmap")
    with pytest.raises(EngineError, match=re.escape(message)):
        CountEncoder(columns=["c"]).fit([corrupt])


# REGRESSION: EngineError was raised from a C string, so a message ended at a
# NUL byte in a name, and one holding a byte that is not UTF-8, here a Parquet
# column name, surfaced as UnicodeDecodeError instead.
def test_engine_error_messages_keep_every_byte(tmp_path: Path) -> None:
    pq.write_table(pa.table({"x": [1.0]}), tmp_path / "plain.parquet")
    with pytest.raises(EngineError) as nul:
        Pipeline([("s", Select(["a\x00b"]))]).fit([tmp_path / "plain.parquet"])
    assert str(nul.value) == "s: select column 'a\x00b' not found in input"
    # Written as "zq", then renamed "z\xff" in the footer.
    good, bad = tmp_path / "good.parquet", tmp_path / "bad.parquet"
    pq.write_table(pa.table({"zq": [1.0]}), good, store_schema=False)
    data = good.read_bytes()
    assert data.count(b"zq") == 2
    bad.write_bytes(data.replace(b"zq", b"z\xff"))
    with pytest.raises(EngineError) as invalid:
        Pipeline([("s", Select(["zq"]))]).fit([bad, good])
    assert str(invalid.value) == f"{good}: column 'z\\xff' is missing (present in {bad})"


def test_empty_input_and_standalone_transformer(tmp_path: Path) -> None:
    table = pa.table({"x": [1.0, 2.0, 3.0]})
    pipeline = _fit(tmp_path, table, [("scale", StandardScaler(columns=["x"]))])
    pq.write_table(table.slice(0, 0), tmp_path / "empty.parquet")
    (part,) = pipeline.transform_parquet([tmp_path / "empty.parquet"], output_dir=tmp_path / "empty-out")
    result = pq.read_table(part)
    assert result.num_rows == 0
    assert result.column_names == ["x"]
    assert result.schema.field("x").type == pa.float64()
    standalone = StandardScaler(columns=["x"]).fit([tmp_path / "fit.parquet"])
    source = [tmp_path / "fit.parquet"]
    alone = pq.read_table(standalone.transform_parquet(source, output_dir=tmp_path / "alone"))
    assert alone.equals(pq.read_table(pipeline.transform_parquet(source, output_dir=tmp_path / "piped")))
    direct = standalone.transform_memmap(source, output_dir=tmp_path / "standalone")
    assert json.loads(direct.read_text())["rows"] == 3


def test_adjacent_scalers_preserve_intermediate_error_stage(tmp_path: Path) -> None:
    pipeline = _fit(
        tmp_path,
        pa.table({"x": [-0.5, 0.5]}),
        [
            ("first", StandardScaler(columns=["x"], with_mean=False)),
            ("second", StandardScaler(columns=["x"], with_mean=False)),
        ],
    )
    source = tmp_path / "overflow.parquet"
    pq.write_table(pa.table({"x": [0.0, np.finfo(np.float64).max]}), source)
    with pytest.raises(EngineError, match="second.*not finite"):
        pipeline.transform_parquet([source], output_dir=tmp_path / "out")


def test_concurrent_same_handle_uses_each_input_schema_snapshot(tmp_path: Path) -> None:
    pipeline = _fit(tmp_path, pa.table({"x": [1.0, 2.0, 3.0]}), [("scale", StandardScaler(columns=["x"]))])
    sources = []
    tables = []
    for index in range(8):
        table = pa.table({f"passthrough_{index}": [index] * 9, "x": [1.0, 2.0, 3.0] * 3})
        path = tmp_path / f"input-{index}.parquet"
        pq.write_table(table, path, row_group_size=2)
        sources.append(path)
        tables.append(table)

    def transform(index: int) -> None:
        parts = pipeline.transform_parquet([sources[index]], output_dir=tmp_path / f"output-{index}")
        parquet = pa.concat_tables([pq.read_table(part) for part in parts])
        assert parquet.to_pylist() == [pipeline.transform_dict(row) for row in tables[index].to_pylist()]
        assert parquet.column_names == [f"passthrough_{index}", "x"]

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(transform, range(8)))


def _directory_alias(tmp_path: Path, name: str, alias_kind: str) -> tuple[Path, Path]:
    directory = tmp_path / name
    directory.mkdir()
    if alias_kind == "case":
        alias = tmp_path / name.lower()
        if not alias.exists():
            pytest.skip("filesystem is case-sensitive")
        assert alias.samefile(directory)
    else:
        alias = tmp_path / (name + "-alias")
        alias.symlink_to(directory, target_is_directory=True)
    return directory, alias


@pytest.mark.parametrize("kind", ["parquet", "memmap"])
@pytest.mark.parametrize("alias_kind", ["symlink", "case"])
def test_same_output_directory_aliases_publish_one_complete_run(
    tmp_path: Path,
    kind: str,
    alias_kind: str,
) -> None:
    directory, alias = _directory_alias(tmp_path, "Output", alias_kind)
    pipeline = _fit(tmp_path, pa.table({"x": [1.0, 2.0]}), [("scale", StandardScaler(columns=["x"]))])
    artifact = tmp_path / "artifact"
    pipeline.save(artifact)
    other = Pipeline.load(artifact, threads=4)
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    pq.write_table(pa.table({"x": [1.0] * 13}), first, row_group_size=2)
    pq.write_table(pa.table({"x": [2.0] * 5}), second, row_group_size=2)
    with ThreadPoolExecutor(max_workers=2) as executor:
        if kind == "parquet":
            a = executor.submit(pipeline.transform_parquet, [first], output_dir=directory)
            b = executor.submit(other.transform_parquet, [second], output_dir=alias)
        else:
            a = executor.submit(pipeline.transform_memmap, [first], output_dir=directory)
            b = executor.submit(other.transform_memmap, [second], output_dir=alias)
        a.result()
        b.result()
    assert not list(directory.glob("*.tmp"))
    if kind == "parquet":
        parts = sorted(directory.glob("part-*.parquet"))
        values = pa.concat_tables([pq.read_table(path) for path in parts])["x"].to_pylist()
        assert values in ([-1.0] * 13, [1.0] * 5)
        assert len(parts) == (7 if len(values) == 13 else 3)
    else:
        index = json.loads((directory / "index.json").read_text())
        values = np.fromfile(directory / "data.mmap", dtype=np.float64).tolist()
        assert values in ([-1.0] * 13, [1.0] * 5)
        assert index["rows"] == len(values)


@pytest.mark.parametrize("alias_kind", ["symlink", "case"])
def test_concurrent_artifact_saves_publish_one_complete_manifest(tmp_path: Path, alias_kind: str) -> None:
    directory, alias = _directory_alias(tmp_path, "Artifact", alias_kind)
    pipelines = []
    expected = []
    for prefix in ("a", "b"):
        source = tmp_path / f"{prefix}.parquet"
        pq.write_table(pa.table({"key": [f"{prefix}-{i:05d}" for i in range(2048)]}), source)
        pipeline = Pipeline([("encode", LabelEncoder(columns=["key"]))]).fit([source], threads=1)
        handle = pipeline._binding[0]
        assert handle is not None
        expected.append(handle.manifest_json())
        pipelines.append(pipeline)
    start = Barrier(2)

    def save(index: int) -> None:
        destination = directory if index == 0 else alias
        try:
            for _ in range(8):
                start.wait()
                pipelines[index].save(destination)
        except BaseException:
            start.abort()
            raise

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(save, range(2)))
    assert (directory / "manifest.json").read_text() in expected
    assert [path.name for path in directory.iterdir()] == ["manifest.json"]
    restored = Pipeline.load(directory)
    encoder = restored["encode"]
    assert isinstance(encoder, LabelEncoder)
    assert encoder.vocab_size("key") == 2049
    assert restored.transform_dict({"key": "a-00000"}) in ({"key": 0}, {"key": 1})


@pytest.fixture(scope="module")
def large_keys(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write 200,000 distinct keys, which take tens of milliseconds to fit or encode.

    Args:
        tmp_path_factory: pytest's session-wide temporary directory factory.

    Returns:
        The Parquet file.

    """
    source = tmp_path_factory.mktemp("large") / "keys.parquet"
    pq.write_table(pa.table({"key": [f"key-{i:07d}" for i in range(200_000)]}), source)
    return source


@pytest.fixture(scope="module")
def large_artifact(large_keys: Path) -> Path:
    """Save a pipeline whose artifact takes tens of milliseconds to write or parse.

    Args:
        large_keys: The keys the pipeline is fitted on.

    Returns:
        The artifact directory.

    """
    Pipeline([("encode", LabelEncoder(columns=["key"]))]).fit([large_keys]).save(large_keys.parent / "artifact")
    return large_keys.parent / "artifact"


@pytest.fixture(scope="module")
def large_numbers(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write 2,000,000 i64 zeros, a file of about 9 kB whose memmap holds 16 MB.

    Args:
        tmp_path_factory: pytest's session-wide temporary directory factory.

    Returns:
        The Parquet file.

    """
    source = tmp_path_factory.mktemp("numbers") / "numbers.parquet"
    pq.write_table(pa.table({"code": np.zeros(2_000_000, dtype=np.int64)}), source)
    return source


def _longest_pause_during(call: Callable[[], object]) -> tuple[float, float]:
    """Run a call while another thread wakes every millisecond, and find the longest time that thread slept in it.

    Holding the GIL for the whole call keeps the other thread asleep for all of
    it; releasing it lets that thread wake about every millisecond.

    Args:
        call: The call to measure.

    Returns:
        The longest stretch of the call in which the other thread did not wake, and the call's duration, both in
        milliseconds.

    """
    wakeups: list[float] = []
    stop = threading.Event()

    def tick() -> None:
        while not stop.is_set():
            time.sleep(0.001)
            wakeups.append(time.perf_counter())

    ticker = threading.Thread(target=tick)
    ticker.start()
    try:
        time.sleep(0.02)  # let the ticker reach its loop
        start = time.perf_counter()
        call()
        end = time.perf_counter()
    finally:
        stop.set()
        ticker.join()
    inside: list[float] = [start, *(wakeup for wakeup in wakeups if start < wakeup < end), end]
    return max(later - earlier for earlier, later in itertools.pairwise(inside)) * 1e3, (end - start) * 1e3


def _first_that_lets_threads_run(measure: Callable[[], tuple[float, float]]) -> tuple[float, float]:
    """Measure up to three times, and stop at the first call whose longest pause is under half of it.

    One late wakeup on a loaded machine can take half of a call that lasts
    tens of milliseconds. A call that holds the GIL fails every try, because
    the other thread sleeps through each whole call.

    Args:
        measure: Makes the call afresh and measures it with _longest_pause_during.

    Returns:
        The first measurement under the bound, or the third.

    """
    longest, duration = measure()
    for _ in range(2):
        if longest < duration / 2:
            break
        longest, duration = measure()
    return longest, duration


@pytest.mark.parametrize("operation", ["save", "load", "pickle.dumps", "pickle.loads", "stages_state"])
def test_artifact_calls_let_other_threads_run(large_artifact: Path, tmp_path: Path, operation: str) -> None:
    # On the standard build these calls stopped every other thread for their
    # whole duration: 1.2 s for a 2,000,000-category save. A free-threaded
    # build passes trivially; the Standard-CPython CI job is where it can fail.
    def measure() -> tuple[float, float]:
        pipeline = Pipeline.load(large_artifact)  # fresh: no manifest cached on its handle yet
        payload = pickle.dumps(Pipeline.load(large_artifact))
        calls: dict[str, Callable[[], object]] = {
            "save": lambda: pipeline.save(tmp_path / "copy"),
            "load": lambda: Pipeline.load(large_artifact),
            "pickle.dumps": lambda: pickle.dumps(pipeline),
            "pickle.loads": lambda: pickle.loads(payload).transform_dict({"key": "key-0000001"}),
            "stages_state": pipeline.stages_state,
        }
        return _longest_pause_during(calls[operation])

    longest, duration = _first_that_lets_threads_run(measure)
    # Holding the GIL keeps the other thread asleep for the whole call.
    # Releasing it lets that thread wake every 1.3 ms at most on an idle
    # machine (measured on an Apple M4). A loaded machine stretches the
    # sleeps: a macOS release runner woke only 22 times in a 622 ms save, one
    # per 28 ms. So the bound is half the call, which a call that holds the
    # GIL cannot meet however fast or slow the machine is.
    assert longest < duration / 2, f"{operation}: another thread slept {longest:.0f} ms of a {duration:.0f} ms call"


@pytest.mark.parametrize(
    "operation", ["fit", "transform_parquet", "transform_memmap", "parquet_to_memmap", "stage_state"]
)
def test_batch_calls_let_other_threads_run(
    large_keys: Path, large_artifact: Path, large_numbers: Path, tmp_path: Path, operation: str
) -> None:
    # The check and the bound of the test above, for the calls that read or
    # write data. A free-threaded build passes trivially here too, unless
    # PYTHON_GIL=1 turns its GIL on. Each call reads its input three times, on
    # one thread so that more cores do not shorten it: 37 to 52 ms, against 36
    # to 44 ms for save and stage_state (Apple M4). One read takes 16 to 29 ms,
    # and a late wakeup on a loaded machine is a larger share of a shorter
    # call. stage_state is measured on the handle: a fitted attribute also
    # parses the state with json.loads, which holds the GIL, 27 ms against
    # stage_state's 38 ms for these 200,000 keys (Apple M4), too close to the
    # bound.
    pipeline = Pipeline.load(large_artifact, threads=1)
    handle = pipeline._binding[0]
    assert handle is not None
    keys = [large_keys] * 3
    numbers = [large_numbers] * 3
    calls: dict[str, Callable[[], object]] = {
        "fit": lambda: Pipeline([("encode", LabelEncoder(columns=["key"]))]).fit(keys, threads=1),
        "transform_parquet": lambda: pipeline.transform_parquet(keys, output_dir=tmp_path / "parquet"),
        "transform_memmap": lambda: pipeline.transform_memmap(keys, output_dir=tmp_path / "memmap"),
        "parquet_to_memmap": lambda: parquet_to_memmap(numbers, output_dir=tmp_path / "memmap", threads=1),
        "stage_state": lambda: handle.stage_state("encode"),
    }
    longest, duration = _first_that_lets_threads_run(lambda: _longest_pause_during(calls[operation]))
    assert longest < duration / 2, f"{operation}: another thread slept {longest:.0f} ms of a {duration:.0f} ms call"


@pytest.mark.parametrize("kind", ["parquet", "memmap", "convert"])
def test_case_alias_output_directory_cannot_overwrite_its_input(tmp_path: Path, kind: str) -> None:
    directory, alias = _directory_alias(tmp_path, "Output", "case")
    table = pa.table({"x": [1.0, 2.0]})
    pipeline = _fit(tmp_path, table, [("scale", StandardScaler(columns=["x"]))])
    source = directory / "part-00000.parquet"
    pq.write_table(table, source)
    before = source.read_bytes()
    transform = {
        "parquet": pipeline.transform_parquet,
        "memmap": pipeline.transform_memmap,
        "convert": parquet_to_memmap,
    }[kind]
    with pytest.raises(EngineError, match="inside the output directory"):
        transform([source], output_dir=alias)
    assert source.read_bytes() == before
