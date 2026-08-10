"""
Vector tiles from karttapullautin's intermediate output.

Reads the ``.dxf.bin`` files karttapullautin writes with ``savetempfiles=1`` (contours, formlines,
cliffs, dotknolls) and the classified bitmaps it writes with ``vege_bitmode=1`` (vegetation,
water, boulders), and cuts them into Mapbox Vector Tiles plus a MapLibre style.

They land in the same output directory as the PNGs, cropped to the same tile bbox and georeferenced
by the same kind of ``.pgw`` sidecar, so :func:`karttapullautin2tiles.list_tiles` applies unchanged.

Water, black ground detail and boulders need karttapullautin with the patch in ``patches/``.
Undergrowth, the low/high vegetation overlays and the contour elevation labels are missing:
``undergrowth_bit.png`` marks density with 38 m circles rather than the stripes that are drawn,
and the rest has no per-tile export at all.
"""

from __future__ import annotations

import gzip
import json
import math
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import mapbox_vector_tile
import mercantile
import numpy as np
import rasterio.features
import rasterio.transform
from PIL import Image
from pmtiles.tile import Compression, TileType, zxy_to_tileid
from pmtiles.writer import Writer
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon, box, mapping
from shapely.ops import transform as shapely_transform
from shapely.ops import unary_union

WEB_MERCATOR = "EPSG:3857"

#: Tile extent. MapLibre rescales tile geometry to 8192 internally.
DEFAULT_EXTENT = 8192

#: Simplification tolerance, in tile units -- the grid the geometry is rounded onto, so the same
#: number holds at every zoom level.
DEFAULT_TOLERANCE = 0.5

#: Screen pixels a line never falls below, so thin lines stay visible under overzoom.
MIN_LINE_PX = 1.0

#: Ground metres per render pixel: karttapullautin renders at 600 dpi and 1:10000.
METRES_PER_RENDER_PIXEL = 254.0 / 600.0

#: Classes in `vegetation_bit.png`: 0 background, 1 yellow, 2 + n green shade n.
VEGE_BACKGROUND = 0
VEGE_YELLOW = 1
VEGE_FIRST_GREEN = 2

#: Classes in `water_bit.png`: 1 water, 2 black ground detail.
WATER = 1
WATER_BLACK = 2

YELLOW_RGB = (255, 219, 166)
BROWN_RGB = (166, 85, 43)
PURPLE_RGB = (200, 0, 200)
WATER_RGB = (29, 190, 255)
BLACK_RGB = (0, 0, 0)


@dataclass(frozen=True)
class Layer:
    """
    One tile layer and how a style draws it.

    Parameters
    ----------
    name
        Layer name in the tile.
    source
        Suffix of the karttapullautin file it is read from, e.g. ``_contours.dxf.bin``.
    dxf_layers
        DXF layer names that belong to it.
    kind
        ``line``, ``point`` or ``area``.
    width
        Line width in ground metres, carried per feature so the style scales it by zoom.
    dash
        Dash and gap length in render pixels.
    """

    name: str
    source: str
    dxf_layers: tuple[str, ...] = ()
    kind: str = "line"
    color: tuple[int, int, int] = BROWN_RGB
    width: float = 0.0
    dash: tuple[float, float] | None = None


def _render_px(pixels: float) -> float:
    """A width in render pixels, in ground metres."""
    return pixels * METRES_PER_RENDER_PIXEL


def _brush(curvew: float) -> float:
    """
    Ground width of the square brush ``draw_curves`` strokes with.

    It offsets the segment over ``-curvew - 0.5 .. curvew + 0.5`` in both axes, so a ``curvew`` of
    2 covers five pixels rather than two.
    """
    return _render_px(2 * curvew + 1)


#: In the order ``render.rs`` composites them, bottom first: ``draw_curves`` runs before the
#: point symbols, water and cliffs, so the curves sit underneath all of them.
LAYERS: tuple[Layer, ...] = (
    Layer("vegetation", "_vege_bit.png", kind="area"),
    Layer(
        "formlines",
        "_formlines.dxf.bin",
        dxf_layers=("formline", "formline_depression"),
        width=_brush(1.5),
        dash=(60.0, 12.0),
    ),
    Layer("contours", "_contours.dxf.bin", dxf_layers=("contour",), width=_brush(2.0)),
    Layer("contours_index", "_contours.dxf.bin", dxf_layers=("contour_index",), width=_brush(3.5)),
    Layer(
        "depressions",
        "_contours.dxf.bin",
        dxf_layers=("depression", "depression_index"),
        color=PURPLE_RGB,
        width=_brush(2.0),
    ),
    Layer(
        "dotknolls",
        "_dotknolls.dxf.bin",
        dxf_layers=("dotknoll", "udepression", "uglydotknoll", "uglyudepression"),
        kind="point",
        width=_render_px(7.0),
    ),
    Layer("blocks", "_blocks_bit.png", kind="area", color=BLACK_RGB),
    Layer("water", "_water_bit.png", kind="area"),
    Layer("cliffs2", "_c2g.dxf.bin", dxf_layers=("cliff2",), color=BLACK_RGB, width=_render_px(6.0)),
    Layer("cliffs3", "_c3g.dxf.bin", dxf_layers=("cliff3", "cliff4"), color=BLACK_RGB, width=_render_px(6.0)),
)


#: ``Classification`` in ``geometry.rs``, in declaration order -- which is what bincode stores.
CLASSIFICATIONS: tuple[str, ...] = (
    "cont",
    "contour",
    "contour_index",
    "contour_intermed",
    "contour_index_intermed",
    "depression",
    "depression_index",
    "depression_intermed",
    "depression_index_intermed",
    "formline",
    "formline_depression",
    "dotknoll",
    "udepression",
    "uglydotknoll",
    "uglyudepression",
    "1010",
    "cliff2",
    "cliff3",
    "cliff4",
)


class _Bincode:
    """
    Reader for bincode 2's standard configuration: little endian, variable-length integers.

    Integers below 251 are one byte; 251, 252, 253 and 254 introduce a 2, 4, 8 or 16 byte value.
    Floats are fixed width, collection lengths and enum discriminants are integers.
    """

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def _take(self, count: int) -> bytes:
        chunk = self.data[self.pos : self.pos + count]
        if len(chunk) != count:
            raise ValueError("truncated dxf.bin")
        self.pos += count
        return chunk

    def integer(self) -> int:
        marker = self._take(1)[0]
        if marker < 251:
            return marker
        width = {251: 2, 252: 4, 253: 8, 254: 16}[marker]
        return int.from_bytes(self._take(width), "little")

    def float(self) -> float:
        return struct.unpack("<d", self._take(8))[0]

    def string(self) -> str:
        return self._take(self.integer()).decode("utf-8")

    def sequence(self, read_item):
        return [read_item() for _ in range(self.integer())]


def read_dxf_bin(path: Path) -> Iterator[tuple[str, str, list[tuple[float, float]], float | None]]:
    """
    Read karttapullautin's ``.dxf.bin``, the bincode serialisation of its ``BinaryDxf``.

    Yields the same tuples as :func:`parse_dxf` in the same order. Preferred over the DXF text,
    which is six times larger and only written when ``output_dxf=1``.

    Yields
    ------
    Tuples of (entity type, layer name, points, elevation).
    """
    reader = _Bincode(path.read_bytes())
    version = reader.string()
    if version != "1" and not version.startswith("2."):
        raise ValueError(f"{path} has unsupported dxf.bin version {version!r}")
    for _ in range(4):
        reader.float()

    def point2() -> tuple[float, float]:
        return (reader.float(), reader.float())

    def point3() -> tuple[float, float]:
        x, y = reader.float(), reader.float()
        reader.float()
        return (x, y)

    for _ in range(reader.integer()):
        variant = reader.integer()
        if variant == 0:
            points = reader.sequence(point2)
            classes = reader.sequence(reader.integer)
            for point, index in zip(points, classes, strict=True):
                yield "POINT", CLASSIFICATIONS[index], [point], None
        elif variant in (1, 2):
            vertex = point2 if variant == 1 else point3
            lines = reader.sequence(lambda vertex=vertex: reader.sequence(vertex))
            if variant == 1:
                classes = [(index, None) for index in reader.sequence(reader.integer)]
            else:
                classes = reader.sequence(lambda: (reader.integer(), reader.float()))
            for line, (index, elevation) in zip(lines, classes, strict=True):
                yield "POLYLINE", CLASSIFICATIONS[index], line, elevation
        else:
            raise ValueError(f"{path} has unknown geometry variant {variant}")


def parse_dxf(path: Path) -> Iterator[tuple[str, str, list[tuple[float, float]], float | None]]:
    """
    Read the DXF subset karttapullautin writes.

    Its writer emits ``POINT`` and ``POLYLINE``/``VERTEX``/``SEQEND``, with the class in group code
    8 and the elevation in code 38.

    Yields
    ------
    Tuples of (entity type, layer name, points, elevation).
    """
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        entity: str | None = None
        layer = ""
        elevation: float | None = None
        points: list[tuple[float, float]] = []
        x = y = None

        for code, value in _group_codes(fh):
            if code == 0:
                if entity == "VERTEX" and x is not None and y is not None:
                    points.append((x, y))
                if value != "VERTEX":
                    if entity in ("POLYLINE", "VERTEX", "SEQEND") and points:
                        yield "POLYLINE", layer, points, elevation
                        points = []
                    if entity == "POINT" and x is not None and y is not None:
                        yield "POINT", layer, [(x, y)], elevation
                if value == "POLYLINE":
                    points = []
                    elevation = None
                entity = value
                x = y = None
            elif code == 8:
                layer = value
            elif code == 10:
                x = float(value)
            elif code == 20:
                y = float(value)
            elif code == 38:
                elevation = float(value)

        if entity == "VERTEX" and x is not None and y is not None:
            points.append((x, y))
        if points:
            yield "POLYLINE", layer, points, elevation


def _group_codes(fh) -> Iterator[tuple[int, str]]:
    """DXF is a flat stream of (integer code, value) line pairs."""
    while True:
        code_line = fh.readline()
        value_line = fh.readline()
        if not code_line or not value_line:
            return
        try:
            code = int(code_line.strip())
        except ValueError:
            continue
        yield code, value_line.strip()


def read_worldfile(path: Path) -> rasterio.transform.Affine:
    """The six numbers of a ``.pgw``, as an affine transform."""
    a, d, b, e, c, f = (float(line) for line in path.read_text().split()[:6])
    return rasterio.transform.Affine(a, b, c, d, e, f)


def classified_areas(png: Path, pgw: Path, simplify: float) -> Iterator[tuple[int, Polygon]]:
    """
    Polygons per class from one of karttapullautin's classified bitmaps.

    The pixel values are palette classes, so every class is a mask and every mask a set of polygons.
    ``simplify`` is in the CRS's units and removes the pixel staircase.
    """
    array = np.array(Image.open(png))
    transform = read_worldfile(pgw)

    for value in np.unique(array):
        if value == VEGE_BACKGROUND:
            continue
        mask = (array == value).astype(np.uint8)
        for geometry, _ in rasterio.features.shapes(mask, mask=mask.astype(bool), transform=transform):
            rings = geometry["coordinates"]
            polygon = Polygon(rings[0], rings[1:])
            if simplify:
                polygon = polygon.simplify(simplify, preserve_topology=True)
            if not polygon.is_empty and polygon.is_valid:
                yield int(value), polygon


def _source_for(in_dir: Path, stem: str, layer: Layer) -> Path | None:
    """The layer's file for one tile: the ``.dxf.bin`` if it is there, else the DXF text."""
    source = in_dir / f"{stem}{layer.source}"
    if source.exists():
        return source
    text = source.with_suffix("")
    return text if source.name.endswith(".bin") and text.exists() else None


def _read_entities(source: Path) -> Iterator[tuple[str, str, list[tuple[float, float]], float | None]]:
    return read_dxf_bin(source) if source.suffix == ".bin" else parse_dxf(source)


def load_vector_dir(in_dir: Path, proj: str, pattern: str = "*depr*.pgw", simplify: float = 0.5) -> dict[str, list]:
    """
    Read every layer of every tile in a karttapullautin output directory, in web mercator.

    Returns one list of ``(geometry, properties)`` per layer name. Everything is held in memory at
    once, so this is called per parent tile the way :func:`karttapullautin2tiles.make_tiles` is.
    """
    to_mercator = Transformer.from_crs(proj, WEB_MERCATOR, always_xy=True).transform
    collected: dict[str, list] = {layer.name: [] for layer in LAYERS}

    for pgw in sorted(in_dir.glob(pattern)):
        stem = pgw.name.split("_depr")[0].removesuffix(".pgw")
        for layer in LAYERS:
            source = _source_for(in_dir, stem, layer)
            if source is None:
                continue
            if layer.kind == "area":
                sidecar = source.with_suffix(".pgw")
                if not sidecar.exists():
                    continue
                for value, polygon in classified_areas(source, sidecar, simplify):
                    collected[layer.name].append((shapely_transform(to_mercator, polygon), {"c": value}))
                continue
            for entity, dxf_layer, points, elevation in _read_entities(source):
                if dxf_layer not in layer.dxf_layers:
                    continue
                if entity == "POINT":
                    geometry = Point(points[0])
                elif len(points) > 1:
                    geometry = LineString(points)
                else:
                    continue
                properties = {"w": round(layer.width, 3)}
                if elevation is not None:
                    properties["h"] = elevation
                collected[layer.name].append((shapely_transform(to_mercator, geometry), properties))

    return collected


def make_vector_tiles(
    in_dir: Path,
    out_dir: Path,
    tiles: list[mercantile.Tile],
    *,
    proj: str,
    pattern: str = "*depr*.pgw",
    extent: int = DEFAULT_EXTENT,
    tolerance: float = DEFAULT_TOLERANCE,
    buffer_units: int = 64,
) -> int:
    """
    Cut one zoom level of vector tiles from a karttapullautin output directory.

    Only the given zoom is cut; MapLibre overzooms above it. Returns the number of tiles written.
    """
    features = load_vector_dir(in_dir, proj=proj, pattern=pattern, simplify=0.5)
    written = 0

    for tile in tiles:
        bounds = mercantile.xy_bounds(tile)
        metres = (bounds.right - bounds.left) / extent
        clip = box(*bounds).buffer(buffer_units * metres, join_style="mitre")

        layers = []
        for layer in LAYERS:
            encoded = _clip_layer(features[layer.name], clip, tolerance * metres, layer.kind)
            if encoded:
                layers.append({"name": layer.name, "features": encoded})

        if not layers:
            continue

        payload = mapbox_vector_tile.encode(
            layers,
            default_options={
                "quantize_bounds": (bounds.left, bounds.bottom, bounds.right, bounds.top),
                "extents": extent,
                "on_invalid_geometry": mapbox_vector_tile.encoder.on_invalid_geometry_make_valid,
            },
        )

        path = out_dir / str(tile.z) / str(tile.x) / f"{tile.y}.mvt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        written += 1

    return written


def _clip_layer(items, clip, tolerance: float, kind: str) -> list[dict]:
    """Clip a layer's features to one tile and simplify at its rounding grid."""
    out = []
    for geometry, properties in items:
        if not geometry.intersects(clip):
            continue
        piece = geometry if kind == "point" else geometry.intersection(clip)
        if piece.is_empty:
            continue
        if tolerance and kind != "point":
            piece = piece.simplify(tolerance, preserve_topology=(kind == "area"))
            if piece.is_empty:
                continue
        out.append({"geometry": piece, "properties": properties})
    return out


def green_shades(count: int = 11, greentone: int = 200) -> list[tuple[int, int, int]]:
    """Karttapullautin's green ramp, as ``palette.rs`` computes it."""
    if count < 2:
        return [(greentone, 254, greentone)]
    return [
        (
            int(greentone - greentone / (count - 1) * i),
            int(254.0 - (74.0 / (count - 1)) * i),
            int(greentone - greentone / (count - 1) * i),
        )
        for i in range(count)
    ]


def _rgb(color: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def _width_expression(zoom: int, latitude: float) -> list:
    """A per-feature width in ground metres, drawn as screen pixels."""

    def scale(z: int) -> float:
        return 2**z * 256 / (2 * math.pi * 6378137) / math.cos(math.radians(latitude))

    # Ground metres per pixel halve per zoom level, so base-2 interpolation is exact.
    return [
        "interpolate",
        ["exponential", 2],
        ["zoom"],
        zoom - 4,
        ["max", MIN_LINE_PX, ["*", ["get", "w"], scale(zoom - 4)]],
        zoom + 4,
        ["max", MIN_LINE_PX, ["*", ["get", "w"], scale(zoom + 4)]],
    ]


#: How a source has to be declared per renderer. The style is otherwise identical for both.
FLAVOURS = ("maplibre", "mapbox", "xyz")


def source_declaration(
    url: str,
    *,
    flavour: str,
    zoom: int,
    bounds: tuple[float, float, float, float],
) -> dict:
    """
    The style's source entry for one renderer.

    MapLibre GL JS dispatches a PMTiles archive on the ``pmtiles://`` scheme its protocol plugin is
    registered under; Mapbox GL JS 3.21 and newer take the plain URL and go by the file extension.
    ``xyz`` is for an archive unpacked behind a ``z/x/y`` endpoint, which both read the same way.
    """
    if flavour not in FLAVOURS:
        raise ValueError(f"unknown flavour {flavour!r}, expected one of {', '.join(FLAVOURS)}")

    if flavour == "xyz":
        return {
            "type": "vector",
            "tiles": [url],
            "minzoom": zoom,
            "maxzoom": zoom,
            "bounds": list(bounds),
        }
    return {"type": "vector", "url": f"pmtiles://{url}" if flavour == "maplibre" else url}


def build_style(
    source: dict,
    *,
    zoom: int,
    bounds: tuple[float, float, float, float],
    greenshades: int = 11,
    greentone: int = 200,
    name: str = "mapant",
) -> dict:
    """
    A style reproducing the raster map's appearance from those tiles.

    Everything but ``source`` is renderer-independent: layer order is :data:`LAYERS`, widths come
    from the features and colours from the style, and both MapLibre GL JS and Mapbox GL JS read the
    expressions used here.
    """
    latitude = (bounds[1] + bounds[3]) / 2
    width = _width_expression(zoom, latitude)

    vegetation_colors: list = ["match", ["get", "c"], VEGE_YELLOW, _rgb(YELLOW_RGB)]
    for index, shade in enumerate(green_shades(greenshades, greentone)):
        vegetation_colors += [VEGE_FIRST_GREEN + index, _rgb(shade)]
    vegetation_colors.append("#ffffff")

    layers: list[dict] = [
        {"id": "paper", "type": "background", "paint": {"background-color": "#ffffff"}},
    ]

    for layer in LAYERS:
        if layer.name == "vegetation":
            layers.append(
                {
                    "id": layer.name,
                    "type": "fill",
                    "source": name,
                    "source-layer": layer.name,
                    "paint": {"fill-color": vegetation_colors, "fill-antialias": False},
                }
            )
        elif layer.name == "water":
            layers.append(
                {
                    "id": layer.name,
                    "type": "fill",
                    "source": name,
                    "source-layer": layer.name,
                    "paint": {
                        "fill-color": ["match", ["get", "c"], WATER, _rgb(WATER_RGB), _rgb(BLACK_RGB)],
                        "fill-antialias": False,
                    },
                }
            )
        elif layer.kind == "area":
            layers.append(
                {
                    "id": layer.name,
                    "type": "fill",
                    "source": name,
                    "source-layer": layer.name,
                    "paint": {"fill-color": _rgb(layer.color), "fill-antialias": False},
                }
            )
        elif layer.kind == "point":
            layers.append(
                {
                    "id": layer.name,
                    "type": "circle",
                    "source": name,
                    "source-layer": layer.name,
                    "paint": {"circle-color": _rgb(layer.color), "circle-radius": width},
                }
            )
        else:
            paint = {"line-color": _rgb(layer.color), "line-width": width}
            if layer.dash is not None:
                # MapLibre states dashes in multiples of the line width.
                unit = layer.width / METRES_PER_RENDER_PIXEL
                paint["line-dasharray"] = [round(part / unit, 2) for part in layer.dash]
            layers.append(
                {
                    "id": layer.name,
                    "type": "line",
                    "source": name,
                    "source-layer": layer.name,
                    "layout": {"line-cap": "round", "line-join": "round"},
                    "paint": paint,
                }
            )

    return {
        "version": 8,
        "name": name,
        "sources": {name: source},
        "layers": layers,
    }


VIEWER = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<link href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css" rel="stylesheet" />
<style>html,body,#map{{margin:0;height:100%}}</style>
</head>
<body>
<div id="map"></div>
<script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>
<script>
new maplibregl.Map({{
  container: 'map',
  style: './style.json',
  center: [{lon}, {lat}],
  zoom: {zoom},
  maxZoom: 20,
  hash: true
}}).addControl(new maplibregl.NavigationControl());
</script>
</body>
</html>
"""


def write_style_and_viewer(out_dir: Path, style: dict, center: tuple[float, float], zoom: int, title: str) -> None:
    """Write ``style.json`` next to the tiles, plus a viewer that loads it."""
    (out_dir / "style.json").write_text(json.dumps(style, indent=2))
    (out_dir / "viewer.html").write_text(VIEWER.format(title=title, lon=center[0], lat=center[1], zoom=zoom + 1))


#: Attributes each layer carries, for the archive's ``vector_layers``.
LAYER_FIELDS = {"area": {"c": "Number"}, "line": {"w": "Number", "h": "Number"}, "point": {"w": "Number"}}


def coverage(in_dir: Path, proj: str, pattern: str = "*depr*.pgw", simplify: float = 10.0):
    """
    The dissolved footprint of a karttapullautin output directory, in WGS84.

    The union of the rendered tiles rather than their bounding box, so an archive of Bavaria and one
    of Saxony can say precisely where each of them stops.
    """
    to_wgs84 = Transformer.from_crs(proj, "EPSG:4326", always_xy=True).transform
    footprints = []
    for pgw in sorted(in_dir.glob(pattern)):
        png = pgw.with_suffix(".png")
        if not png.exists():
            continue
        transform = read_worldfile(pgw)
        with Image.open(png) as image:
            width, height = image.size
        corners = [transform * corner for corner in ((0, 0), (width, 0), (width, height), (0, height))]
        footprints.append(Polygon(corners))

    if not footprints:
        return Polygon()

    dissolved = unary_union(footprints)
    if simplify:
        dissolved = dissolved.simplify(simplify, preserve_topology=True)
    return shapely_transform(to_wgs84, dissolved)


def pack_pmtiles(
    tile_dir: Path,
    archive: Path,
    *,
    name: str,
    attribution: str = "",
    outline=None,
    tile_format: str = "mvt",
) -> dict:
    """
    Pack a ``z/x/y`` tile directory into a PMTiles archive.

    Writes the coverage into the header's bounds and, as a polygon rather than a box, into the
    metadata under ``coverage``. Returns the metadata.
    """
    suffix = "." + tile_format
    tiles = sorted(tile_dir.glob(f"*/*/*{suffix}"), key=lambda path: tuple(int(part) for part in _zxy(path)))
    if not tiles:
        raise ValueError(f"no *{suffix} tiles under {tile_dir}")

    zooms = {int(_zxy(path)[0]) for path in tiles}
    box_ = outline.bounds if outline is not None and not outline.is_empty else _tile_bounds(tiles)
    west, south, east, north = box_
    center_zoom = min(zooms)

    metadata = {
        "name": name,
        "attribution": attribution,
        "bounds": [west, south, east, north],
        "center": [(west + east) / 2, (south + north) / 2, center_zoom],
        "minzoom": min(zooms),
        "maxzoom": max(zooms),
    }
    if tile_format == "mvt":
        metadata["vector_layers"] = [
            {
                "id": layer.name,
                "fields": LAYER_FIELDS[layer.kind],
                "minzoom": min(zooms),
                "maxzoom": max(zooms),
            }
            for layer in LAYERS
        ]
    if outline is not None and not outline.is_empty:
        metadata["coverage"] = mapping(outline)

    header = {
        "version": 3,
        "tile_type": TileType.MVT if tile_format == "mvt" else TileType[tile_format.upper()],
        "tile_compression": Compression.GZIP if tile_format == "mvt" else Compression.NONE,
        "min_lon_e7": int(west * 1e7),
        "min_lat_e7": int(south * 1e7),
        "max_lon_e7": int(east * 1e7),
        "max_lat_e7": int(north * 1e7),
        "center_zoom": center_zoom,
        "center_lon_e7": int((west + east) / 2 * 1e7),
        "center_lat_e7": int((south + north) / 2 * 1e7),
    }

    with archive.open("wb") as handle:
        writer = Writer(handle)
        for path in tiles:
            z, x, y = (int(part) for part in _zxy(path))
            payload = path.read_bytes()
            if tile_format == "mvt":
                payload = gzip.compress(payload)
            writer.write_tile(zxy_to_tileid(z, x, y), payload)
        writer.finalize(header, metadata)

    return metadata


def _zxy(path: Path) -> tuple[str, str, str]:
    return path.parent.parent.name, path.parent.name, path.stem


def _tile_bounds(tiles: list[Path]) -> tuple[float, float, float, float]:
    west = south = math.inf
    east = north = -math.inf
    for path in tiles:
        z, x, y = (int(part) for part in _zxy(path))
        bounds = mercantile.bounds(mercantile.Tile(x, y, z))
        west, south = min(west, bounds.west), min(south, bounds.south)
        east, north = max(east, bounds.east), max(north, bounds.north)
    return west, south, east, north
