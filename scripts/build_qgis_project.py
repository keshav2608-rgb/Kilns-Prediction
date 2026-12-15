"""Generate a portable QGIS (.qgs) project linking Delhi NCT boundary, detections, receptors, and GeoTIFF."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def build_qgis_project(
    output_path=ROOT / "artifacts" / "qgis" / "delhi_kiln_monitor.qgs",
    boundary_path=ROOT / "configs" / "delhi_nct_boundary_research.geojson",
    detections_path=ROOT / "artifacts" / "live_demo" / "screened_detections.geojson",
    receptors_path=ROOT / "artifacts" / "live_demo" / "delhi_ncr_receptors.geojson",
    raster_path=ROOT / "artifacts" / "live_demo" / "delhi_ncr_s2_rgb.tif",
):
    """Build an XML QGIS 3.x project using relative datasource paths and EPSG:32643 project CRS."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    def rel(target):
        t = Path(target).resolve()
        try:
            return Path("." if t == out.parent else __import__("os").path.relpath(t, out.parent)).as_posix()
        except ValueError:
            return t.as_posix()

    layers = [
        {
            "id": "delhi_boundary",
            "name": "Delhi NCT Research Boundary (geoBoundaries 2011)",
            "type": "vector",
            "provider": "ogr",
            "source": rel(boundary_path),
            "srs": "EPSG:4326",
        },
        {
            "id": "screened_kilns",
            "name": "Screened Kiln Candidates (EPSG:32643 Screening)",
            "type": "vector",
            "provider": "ogr",
            "source": rel(detections_path),
            "srs": "EPSG:4326",
        },
        {
            "id": "osm_receptors",
            "name": "OSM Receptor Proxies (© OpenStreetMap contributors ODbL)",
            "type": "vector",
            "provider": "ogr",
            "source": rel(receptors_path),
            "srs": "EPSG:4326",
        },
        {
            "id": "sentinel2_rgb",
            "name": "Sentinel-2 L2A RGB Crop",
            "type": "raster",
            "provider": "gdal",
            "source": rel(raster_path),
            "srs": "EPSG:32643",
        },
        {
            "id": "osm_basemap",
            "name": "OpenStreetMap Standard Basemap",
            "type": "raster",
            "provider": "wms",
            "source": "type=xyz&url=https://tile.openstreetmap.org/{z}/{x}/{y}.png&zmax=19&zmin=0",
            "srs": "EPSG:3857",
        },
    ]

    qgis = ET.Element("qgis", {"projectname": "Brick Kiln Compliance Monitor — Delhi NCT", "version": "3.34.0-Prizren"})
    ET.SubElement(qgis, "title").text = "Brick Kiln Compliance Monitor — Delhi NCT"

    proj_crs = ET.SubElement(qgis, "projectCrs")
    srs = ET.SubElement(proj_crs, "spatialrefsys", {"nativeFormat": "Wkt"})
    ET.SubElement(srs, "authid").text = "EPSG:32643"
    ET.SubElement(srs, "description").text = "WGS 84 / UTM zone 43N"

    canvas = ET.SubElement(qgis, "mapcanvas", {"name": "theMapCanvas"})
    ET.SubElement(canvas, "units").text = "meters"
    extent = ET.SubElement(canvas, "extent")
    ET.SubElement(extent, "xmin").text = "680000"
    ET.SubElement(extent, "ymin").text = "3150000"
    ET.SubElement(extent, "xmax").text = "740000"
    ET.SubElement(extent, "ymax").text = "3215000"

    tree = ET.SubElement(qgis, "layer-tree-group")
    for layer in layers:
        ET.SubElement(tree, "layer-tree-layer", {"id": layer["id"], "name": layer["name"], "checked": "Qt::Checked"})

    proj_layers = ET.SubElement(qgis, "projectlayers")
    for layer in layers:
        ml = ET.SubElement(proj_layers, "maplayer", {"type": layer["type"]})
        ET.SubElement(ml, "id").text = layer["id"]
        ET.SubElement(ml, "layername").text = layer["name"]
        ET.SubElement(ml, "datasource").text = layer["source"]
        ET.SubElement(ml, "provider").text = layer["provider"]
        l_srs = ET.SubElement(ml, "srs")
        l_ref = ET.SubElement(l_srs, "spatialrefsys")
        ET.SubElement(l_ref, "authid").text = layer["srs"]

    xml_tree = ET.ElementTree(qgis)
    ET.indent(xml_tree, space="  ")
    xml_tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "qgis" / "delhi_kiln_monitor.qgs"))
    args = parser.parse_args()
    target = build_qgis_project(output_path=args.output)
    print(f"Generated QGIS project: {target}")


if __name__ == "__main__":
    main()
