-- PostGIS Spatial Screening Schema & Query (Delhi NCT / MoEFCC G.S.R. 143(E))
-- Metric CRS: EPSG:32643 (WGS 84 / UTM zone 43N), cross-checked with geography.
-- All flags are screening outputs only: 'potential violation, needs field verification'.

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS admin_boundaries (
    id SERIAL PRIMARY KEY,
    state_iso TEXT NOT NULL,
    state_name TEXT NOT NULL,
    source_note TEXT NOT NULL,
    geom geometry(MultiPolygon, 4326) NOT NULL
);

CREATE TABLE IF NOT EXISTS osm_receptors (
    id BIGSERIAL PRIMARY KEY,
    osm_id TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('habitation_proxy', 'fruit_orchard', 'sensitive_receptor')),
    name TEXT DEFAULT '',
    attribution TEXT NOT NULL DEFAULT '© OpenStreetMap contributors (ODbL)',
    geom geometry(Geometry, 4326) NOT NULL
);

CREATE TABLE IF NOT EXISTS kiln_detections (
    kiln_id TEXT PRIMARY KEY,
    class_name TEXT NOT NULL CHECK (class_name IN ('CFCBK', 'FCBK', 'Zigzag')),
    confidence DOUBLE PRECISION NOT NULL,
    model_id TEXT NOT NULL,
    georeference_source TEXT NOT NULL,
    geom geometry(Polygon, 4326) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_admin_boundaries_geom ON admin_boundaries USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_osm_receptors_geom ON osm_receptors USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_kiln_detections_geom ON kiln_detections USING GIST (geom);

-- Metric screening view using UTM 43N (EPSG:32643)
CREATE OR REPLACE VIEW kiln_compliance_screening AS
WITH kiln_metric AS (
    SELECT
        k.kiln_id,
        k.class_name,
        k.confidence,
        k.geom,
        ST_Transform(k.geom, 32643) AS geom_utm,
        EXISTS (
            SELECT 1 FROM admin_boundaries b
            WHERE b.state_iso = 'IN-DL'
              AND ST_Intersects(b.geom, ST_Centroid(k.geom))
        ) AS inside_delhi_nct
    FROM kiln_detections k
),
nearest_receptor AS (
    SELECT DISTINCT ON (km.kiln_id)
        km.kiln_id,
        r.category AS receptor_category,
        r.name AS receptor_name,
        ST_Distance(km.geom_utm, ST_Transform(r.geom, 32643)) AS receptor_dist_m,
        ST_Distance(km.geom::geography, r.geom::geography) AS receptor_geodesic_m
    FROM kiln_metric km
    LEFT JOIN osm_receptors r
        ON r.category IN ('habitation_proxy', 'fruit_orchard')
       AND ST_DWithin(km.geom_utm, ST_Transform(r.geom, 32643), 5000.0)
    ORDER BY km.kiln_id, receptor_dist_m ASC NULLS LAST
),
nearest_kiln AS (
    SELECT DISTINCT ON (km.kiln_id)
        km.kiln_id,
        ok.kiln_id AS other_kiln_id,
        ST_Distance(km.geom_utm, ok.geom_utm) AS inter_kiln_dist_m
    FROM kiln_metric km
    LEFT JOIN kiln_metric ok
        ON km.kiln_id <> ok.kiln_id
       AND ST_DWithin(km.geom_utm, ok.geom_utm, 5000.0)
    ORDER BY km.kiln_id, inter_kiln_dist_m ASC NULLS LAST
)
SELECT
    km.kiln_id,
    km.class_name,
    km.confidence,
    km.inside_delhi_nct,
    nr.receptor_category,
    nr.receptor_dist_m,
    nr.receptor_geodesic_m,
    nk.other_kiln_id,
    nk.inter_kiln_dist_m,
    CASE
        WHEN km.inside_delhi_nct
          OR COALESCE(nr.receptor_dist_m, 999999) < 800.0
          OR COALESCE(nk.inter_kiln_dist_m, 999999) < 1000.0
          OR km.class_name IN ('FCBK', 'CFCBK')
        THEN 'potential violation, needs field verification'
        ELSE 'no rule trigger in available OSM/boundary data (not proof of compliance)'
    END AS compliance_status
FROM kiln_metric km
LEFT JOIN nearest_receptor nr USING (kiln_id)
LEFT JOIN nearest_kiln nk USING (kiln_id);
