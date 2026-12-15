-- Rules are stored verbatim with each run; no duplicated distance constants.
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE TABLE IF NOT EXISTS screening_runs (
 run_id UUID PRIMARY KEY,
 created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
 rules JSONB NOT NULL,
 receptors JSONB,
 result JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS screened_kilns (
 run_id UUID REFERENCES screening_runs(run_id) ON DELETE CASCADE,
 kiln_id TEXT NOT NULL,
 geom geometry(Polygon,4326) NOT NULL,
 feature JSONB NOT NULL,
 PRIMARY KEY (run_id,kiln_id)
);
CREATE TABLE IF NOT EXISTS osm_receptors (
 run_id UUID REFERENCES screening_runs(run_id) ON DELETE CASCADE,
 receptor_id TEXT NOT NULL,
 category TEXT NOT NULL,
 geom geometry(Geometry,4326) NOT NULL,
 properties JSONB NOT NULL DEFAULT '{}'::jsonb,
 PRIMARY KEY (run_id, receptor_id)
);
CREATE TABLE IF NOT EXISTS kiln_verifications (
 verification_id UUID PRIMARY KEY,
 run_id UUID REFERENCES screening_runs(run_id) ON DELETE CASCADE,
 kiln_id TEXT NOT NULL,
 decision TEXT NOT NULL CHECK (decision IN ('Human verified', 'Human rejected', 'Pending review')),
 reviewer TEXT NOT NULL DEFAULT 'anonymous',
 notes TEXT NOT NULL DEFAULT '',
 created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS screened_kilns_geom ON screened_kilns USING GIST(geom);
CREATE INDEX IF NOT EXISTS osm_receptors_geom ON osm_receptors USING GIST(geom);
CREATE INDEX IF NOT EXISTS screening_runs_created ON screening_runs(created_at DESC);
CREATE INDEX IF NOT EXISTS kiln_verifications_kiln ON kiln_verifications(kiln_id, created_at DESC);
CREATE OR REPLACE VIEW kiln_compliance_screening AS
 SELECT run_id, kiln_id, geom,
 feature->'properties'->>'compliance_status' AS compliance_status,
 feature->'properties'->>'assessment_state' AS assessment_state,
 feature->'properties'->'triggered_rules' AS triggered_rules
 FROM screened_kilns;
