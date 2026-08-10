import struct

import numpy as np
import pytest
from mercantile import Tile
from PIL import Image
from pmtiles.reader import MmapSource, Reader
from pmtiles.tile import TileType
from shapely.geometry import LineString

from karttapullautin2tiles import vector

DXF = "\r\n".join(
    [
        "  0",
        "SECTION",
        "  2",
        "HEADER",
        "  0",
        "ENDSEC",
        "  0",
        "SECTION",
        "  2",
        "ENTITIES",
        "  0",
        "POLYLINE",
        " 66",
        "1",
        "  8",
        "contour",
        " 38",
        "710",
        "  0",
        "VERTEX",
        "  8",
        "contour",
        " 10",
        "593000",
        " 20",
        "5269000",
        " 30",
        "710",
        "  0",
        "VERTEX",
        "  8",
        "contour",
        " 10",
        "593100",
        " 20",
        "5269100",
        " 30",
        "710",
        "  0",
        "SEQEND",
        "  0",
        "POINT",
        "  8",
        "dotknoll",
        " 10",
        "593050",
        " 20",
        "5269050",
        " 50",
        "0",
        "  0",
        "ENDSEC",
        "  0",
        "EOF",
        "",
    ]
)


@pytest.fixture
def dxf_file(tmp_path):
    path = tmp_path / "593_5269_contours.dxf"
    path.write_text(DXF)
    return path


@pytest.fixture
def karttapullautin_dir(tmp_path):
    """A one-tile output directory with a pgw, a contour DXF and a classified bitmap."""
    world = "1.0\n0.0\n0.0\n-1.0\n593000.5\n5269999.5\n"
    (tmp_path / "593_5269_depr.pgw").write_text(world)
    Image.new("RGB", (1000, 1000), "white").save(tmp_path / "593_5269_depr.png")
    (tmp_path / "593_5269_contours.dxf").write_text(DXF)

    classes = np.zeros((1000, 1000), dtype=np.uint8)
    classes[100:200, 100:200] = vector.VEGE_YELLOW
    classes[300:400, 300:400] = vector.VEGE_FIRST_GREEN
    Image.fromarray(classes).save(tmp_path / "593_5269_vege_bit.png")
    (tmp_path / "593_5269_vege_bit.pgw").write_text(world)
    return tmp_path


def test_parse_dxf_reads_polylines_and_points(dxf_file):
    entities = list(vector.parse_dxf(dxf_file))
    assert entities == [
        ("POLYLINE", "contour", [(593000.0, 5269000.0), (593100.0, 5269100.0)], 710.0),
        ("POINT", "dotknoll", [(593050.0, 5269050.0)], 710.0),
    ]


def test_read_worldfile(karttapullautin_dir):
    transform = vector.read_worldfile(karttapullautin_dir / "593_5269_depr.pgw")
    assert transform * (0, 0) == (593000.5, 5269999.5)
    assert transform.a == 1.0
    assert transform.e == -1.0


def test_classified_areas_yields_one_polygon_per_class(karttapullautin_dir):
    areas = list(
        vector.classified_areas(
            karttapullautin_dir / "593_5269_vege_bit.png",
            karttapullautin_dir / "593_5269_vege_bit.pgw",
            simplify=0.5,
        )
    )
    assert sorted(value for value, _ in areas) == [vector.VEGE_YELLOW, vector.VEGE_FIRST_GREEN]
    for _, polygon in areas:
        assert polygon.area == pytest.approx(100 * 100, rel=0.01)


def test_load_vector_dir_reprojects_to_web_mercator(karttapullautin_dir):
    collected = vector.load_vector_dir(karttapullautin_dir, proj="EPSG:25832")

    assert len(collected["contours"]) == 1
    geometry, properties = collected["contours"][0]
    assert isinstance(geometry, LineString)
    assert properties["h"] == 710.0
    assert properties["w"] == pytest.approx(vector._brush(2.0), rel=1e-3)
    # Somewhere over southern Germany, in metres rather than degrees.
    assert 1_100_000 < geometry.coords[0][0] < 1_200_000
    assert 6_000_000 < geometry.coords[0][1] < 6_100_000

    assert len(collected["vegetation"]) == 2


def test_make_vector_tiles_writes_only_covered_tiles(karttapullautin_dir, tmp_path):
    out_dir = tmp_path / "vtiles"
    out_dir.mkdir()
    covered = Tile(x=17315, y=11448, z=15)
    elsewhere = Tile(x=1, y=1, z=15)

    written = vector.make_vector_tiles(karttapullautin_dir, out_dir, [covered, elsewhere], proj="EPSG:25832")

    assert written == 1
    assert (out_dir / "15" / "17315" / "11448.mvt").stat().st_size > 0
    assert not (out_dir / "15" / "1").exists()


BOUNDS = (10.2, 47.5, 10.3, 47.6)


def test_build_style_keeps_layer_order():
    source = vector.source_declaration("http://example.org/{z}/{x}/{y}.mvt", flavour="xyz", zoom=15, bounds=BOUNDS)
    style = vector.build_style(source, zoom=15, bounds=BOUNDS)
    ids = [layer["id"] for layer in style["layers"]]
    assert ids[0] == "paper"
    # draw_curves runs before the point symbols, water and cliffs.
    assert ids.index("vegetation") < ids.index("contours") < ids.index("water") < ids.index("cliffs3")
    assert style["sources"]["mapant"]["minzoom"] == 15


def _varint(value: int) -> bytes:
    if value < 251:
        return bytes([value])
    if value < 2**16:
        return b"\xfb" + value.to_bytes(2, "little")
    return b"\xfc" + value.to_bytes(4, "little")


def _bincode_dxf() -> bytes:
    """One `Polylines3` and one `Points` geometry, as karttapullautin's bincode writes them."""
    out = _varint(1) + b"1"
    out += b"".join(struct.pack("<d", v) for v in (0.0, 1.0, 0.0, 1.0))
    out += _varint(2)

    out += _varint(2) + _varint(1) + _varint(2)
    for x, y, z in [(1.0, 2.0, 710.0), (3.0, 4.0, 710.0)]:
        out += struct.pack("<ddd", x, y, z)
    out += _varint(1) + _varint(vector.CLASSIFICATIONS.index("contour_index")) + struct.pack("<d", 710.0)

    out += _varint(0) + _varint(1) + struct.pack("<dd", 5.0, 6.0)
    out += _varint(1) + _varint(vector.CLASSIFICATIONS.index("dotknoll"))
    return out


def test_read_dxf_bin_decodes_bincode(tmp_path):
    path = tmp_path / "593_5269_contours.dxf.bin"
    path.write_bytes(_bincode_dxf())

    assert list(vector.read_dxf_bin(path)) == [
        ("POLYLINE", "contour_index", [(1.0, 2.0), (3.0, 4.0)], 710.0),
        ("POINT", "dotknoll", [(5.0, 6.0)], None),
    ]


def test_read_dxf_bin_rejects_a_future_version(tmp_path):
    path = tmp_path / "x.dxf.bin"
    path.write_bytes(_varint(1) + b"9" + _bincode_dxf()[2:])

    with pytest.raises(ValueError, match="unsupported dxf.bin version"):
        list(vector.read_dxf_bin(path))


@pytest.mark.parametrize(
    ("flavour", "expected"),
    [
        ("maplibre", {"type": "vector", "url": "pmtiles://https://example.org/a.pmtiles"}),
        ("mapbox", {"type": "vector", "url": "https://example.org/a.pmtiles"}),
    ],
)
def test_source_declaration_differs_only_in_the_scheme(flavour, expected):
    assert (
        vector.source_declaration("https://example.org/a.pmtiles", flavour=flavour, zoom=15, bounds=BOUNDS) == expected
    )


def test_source_declaration_xyz_carries_the_zoom_range():
    source = vector.source_declaration("https://example.org/{z}/{x}/{y}.mvt", flavour="xyz", zoom=15, bounds=BOUNDS)
    assert source["tiles"] == ["https://example.org/{z}/{x}/{y}.mvt"]
    assert source["minzoom"] == source["maxzoom"] == 15
    assert source["bounds"] == list(BOUNDS)


def test_source_declaration_rejects_an_unknown_flavour():
    with pytest.raises(ValueError, match="unknown flavour"):
        vector.source_declaration("x", flavour="leaflet", zoom=15, bounds=BOUNDS)


def test_coverage_is_the_dissolved_footprint(karttapullautin_dir):
    outline = vector.coverage(karttapullautin_dir, proj="EPSG:25832")
    west, south, east, north = outline.bounds
    assert 10.23 < west < 10.25
    assert 47.56 < south < 47.58
    assert outline.geom_type == "Polygon"


def test_pack_pmtiles_writes_bounds_and_vector_layers(karttapullautin_dir, tmp_path):
    tile_dir = tmp_path / "vtiles"
    tile_dir.mkdir()
    vector.make_vector_tiles(karttapullautin_dir, tile_dir, [Tile(x=17315, y=11448, z=15)], proj="EPSG:25832")

    outline = vector.coverage(karttapullautin_dir, proj="EPSG:25832")
    archive = tmp_path / "test.pmtiles"
    metadata = vector.pack_pmtiles(tile_dir, archive, name="test", outline=outline)

    assert archive.stat().st_size > 0
    assert metadata["bounds"] == pytest.approx(outline.bounds)
    assert metadata["coverage"]["type"] == "Polygon"
    assert [layer["id"] for layer in metadata["vector_layers"]] == [layer.name for layer in vector.LAYERS]

    with archive.open("rb") as handle:
        reader = Reader(MmapSource(handle))
        assert reader.header()["tile_type"] == TileType.MVT
        assert reader.get(15, 17315, 11448) is not None
