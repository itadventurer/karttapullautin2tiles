import numpy as np
import pytest
from mercantile import Tile
from PIL import Image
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
    assert collected["undergrowth"] == []


def test_make_vector_tiles_writes_only_covered_tiles(karttapullautin_dir, tmp_path):
    out_dir = tmp_path / "vtiles"
    out_dir.mkdir()
    covered = Tile(x=17315, y=11448, z=15)
    elsewhere = Tile(x=1, y=1, z=15)

    written = vector.make_vector_tiles(karttapullautin_dir, out_dir, [covered, elsewhere], proj="EPSG:25832")

    assert written == 1
    assert (out_dir / "15" / "17315" / "11448.mvt").stat().st_size > 0
    assert not (out_dir / "15" / "1").exists()


def test_build_style_keeps_layer_order():
    style = vector.build_style("http://example.org/{z}/{x}/{y}.mvt", zoom=15, bounds=(10.2, 47.5, 10.3, 47.6))
    ids = [layer["id"] for layer in style["layers"]]
    assert ids[0] == "paper"
    assert ids.index("vegetation") < ids.index("cliffs3") < ids.index("contours")
    assert style["sources"]["mapant"]["minzoom"] == 15
