"""Real PostGIS checks, enabled only with TEST_DATABASE_URL; no mocked SQL."""
import os
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from kiln_monitor.database import initialize, latest_result, screen_and_store
from kiln_monitor.screening import screen_detections


@unittest.skipUnless(os.environ.get('TEST_DATABASE_URL'),'requires a real PostGIS service')
class PostGISIntegrationTests(unittest.TestCase):
    def test_transactional_screening_and_metric_parity(self):
        url=os.environ['TEST_DATABASE_URL']
        initialize(url)
        feature={'type':'Feature','id':'db-check','geometry':{'type':'Polygon','coordinates':[
            [[77.02,28.99],[77.0201,28.99],[77.0201,28.9901],[77.02,28.9901],[77.02,28.99]]]},
            'properties':{'kiln_id':'db-check','class_name':'Zigzag','confidence':0.8}}
        detections={'type':'FeatureCollection','features':[feature]}
        receptors={'type':'FeatureCollection','features':[{'type':'Feature','id':'village',
            'geometry':{'type':'Point','coordinates':[77.023,28.99]},'properties':{'category':'habitation_proxy'}}]}
        py=screen_detections(detections,receptors)
        db=screen_and_store(url,detections,receptors)
        a=py['features'][0]['properties']['nearest_habitation_or_orchard']['distance_m']
        b=db['features'][0]['properties']['nearest_habitation_or_orchard']['distance_m']
        self.assertAlmostEqual(a,b,places=1)
        self.assertEqual(db['features'][0]['properties']['compliance_status'],py['features'][0]['properties']['compliance_status'])
        self.assertEqual(latest_result(url)['metadata']['run_id'],db['metadata']['run_id'])
