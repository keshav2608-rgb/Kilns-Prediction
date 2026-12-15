"""PostGIS measurements and transactional evidence. JSON is the rules source."""
import json
from pathlib import Path
from uuid import uuid4
from .rules import load_rules
from .screening import screen_detections

SCHEMA = Path(__file__).resolve().parents[2] / 'sql' / 'postgis_screening.sql'


def connect(url):
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError('PostGIS mode requires psycopg[binary] from requirements-app.in') from exc
    try:
        return psycopg.connect(url, connect_timeout=5)
    except psycopg.Error as exc:
        raise RuntimeError('PostGIS is unavailable; no alternate backend was silently selected') from exc


def initialize(url):
    with connect(url) as conn:
        conn.execute(SCHEMA.read_text(encoding='utf-8'))


def screen_and_store(url, detections, receptors=None, rules_config=None):
    config = rules_config or load_rules()
    crs = int(config['metric_crs'].split(':')[1])
    with connect(url) as conn:
        def distance(a, b):
            return float(conn.execute(
                'SELECT ST_Distance(ST_Transform(ST_SetSRID(ST_GeomFromGeoJSON(%s),4326),%s),'
                'ST_Transform(ST_SetSRID(ST_GeomFromGeoJSON(%s),4326),%s))',
                (json.dumps(a), crs, json.dumps(b), crs),
            ).fetchone()[0])
        result = screen_detections(detections, receptors_geojson=receptors, rules_config=config,
            distance_backend=(distance, 'postgis_metric_epsg_' + str(crs)))
        run_id = str(uuid4())
        result['metadata']['run_id'] = run_id
        conn.execute('INSERT INTO screening_runs (run_id,rules,receptors,result) VALUES (%s,%s::jsonb,%s::jsonb,%s::jsonb)',
            (run_id, json.dumps(config), json.dumps(receptors), json.dumps(result)))
        for feature in result['features']:
            conn.execute('INSERT INTO screened_kilns (run_id,kiln_id,geom,feature) '
                'VALUES (%s,%s,ST_SetSRID(ST_GeomFromGeoJSON(%s),4326),%s::jsonb)',
                (run_id, str(feature.get('id')), json.dumps(feature['geometry']), json.dumps(feature)))
        for idx, rec in enumerate((receptors or {}).get('features', []), start=1):
            rec_id = str(rec.get('id') or f'receptor-{idx}')
            rec_props = rec.get('properties') or {}
            conn.execute(
                'INSERT INTO osm_receptors (run_id,receptor_id,category,geom,properties) '
                'VALUES (%s,%s,%s,ST_SetSRID(ST_GeomFromGeoJSON(%s),4326),%s::jsonb)',
                (run_id, rec_id, str(rec_props.get('category') or 'unknown'), json.dumps(rec['geometry']), json.dumps(rec_props)),
            )
        return result


def record_verification(url, kiln_id, decision, reviewer='analyst', notes='', run_id=None):
    """Persist a human review decision ('Human verified', 'Human rejected', 'Pending review')."""
    allowed = ('Human verified', 'Human rejected', 'Pending review')
    if decision not in allowed:
        raise ValueError(f'decision must be one of {allowed}')
    verification_id = str(uuid4())
    with connect(url) as conn:
        conn.execute(
            'INSERT INTO kiln_verifications (verification_id,run_id,kiln_id,decision,reviewer,notes) '
            'VALUES (%s,%s,%s,%s,%s,%s)',
            (verification_id, run_id, str(kiln_id), decision, str(reviewer), str(notes)),
        )
    return {
        'verification_id': verification_id,
        'run_id': run_id,
        'kiln_id': str(kiln_id),
        'decision': decision,
        'reviewer': str(reviewer),
        'notes': str(notes),
    }


def list_verifications(url, kiln_id=None):
    """List persisted human review decisions, newest first."""
    with connect(url) as conn:
        if kiln_id is not None:
            rows = conn.execute(
                'SELECT verification_id,run_id,kiln_id,decision,reviewer,notes,created_at '
                'FROM kiln_verifications WHERE kiln_id=%s ORDER BY created_at DESC',
                (str(kiln_id),),
            ).fetchall()
        else:
            rows = conn.execute(
                'SELECT verification_id,run_id,kiln_id,decision,reviewer,notes,created_at '
                'FROM kiln_verifications ORDER BY created_at DESC'
            ).fetchall()
        return [
            {
                'verification_id': str(r[0]),
                'run_id': str(r[1]) if r[1] else None,
                'kiln_id': r[2],
                'decision': r[3],
                'reviewer': r[4],
                'notes': r[5],
                'created_at': r[6].isoformat() if r[6] else None,
            }
            for r in rows
        ]


def latest_result(url):
    with connect(url) as conn:
        row = conn.execute('SELECT result FROM screening_runs ORDER BY created_at DESC,run_id DESC LIMIT 1').fetchone()
        return row[0] if row else None
