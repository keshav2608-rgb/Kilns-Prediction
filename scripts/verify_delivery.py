"""Record observed tests and infrastructure availability without claiming completion."""
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    os.chdir(ROOT)
    cache = ROOT / '.cache' / 'ultralytics'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR',str(cache))
    output = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    with contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
        result = unittest.TextTestRunner(stream=output,verbosity=2).run(suite)
    weights=ROOT/'artifacts/models/baseline_256_seed42_best.pt'
    expected='4a0fa3f7ba1ab86d2dfa47f44995a0d8afb61f33af0ff730d260fb94e918fe81'
    actual=hashlib.sha256(weights.read_bytes()).hexdigest() if weights.is_file() else None
    import torch
    report={'checked_at':datetime.now(timezone.utc).isoformat(),
        'tests':{'run':result.testsRun,'passed':result.testsRun-len(result.skipped)-len(result.failures)-len(result.errors),
                 'skipped':[reason for _,reason in result.skipped],
                 'failures':len(result.failures),'errors':len(result.errors)},
        'baseline_checkpoint_sha256':actual,'baseline_checkpoint_matches':actual==expected,
        'docker_available':shutil.which('docker') is not None,
        'psql_available':shutil.which('psql') is not None,'cuda_available':torch.cuda.is_available(),
        'final_test_report_exists':(ROOT/'artifacts/final_test/bihar_test_metrics.json').is_file(),
        'final_test_rerun':False,'all_nine_phases_verified_complete':False,
        'blockers':['Unexecuted full Phase 4 comparisons and unavailable augmentation checkpoint',
                    'No measured scene geolocation validation or archived SCL for cached demo',
                    'No verified real receptor/district coverage or consolidated legal applicability',
                    'Container/PostGIS runtime requires an actual successful integration run'],
        'status_document':'docs/delivery-status.md'}
    target=ROOT/'artifacts/delivery'
    target.mkdir(parents=True,exist_ok=True)
    (target/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    (target/'tests.log').write_text(output.getvalue(),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return 0 if result.wasSuccessful() and actual==expected else 1


if __name__=='__main__':
    raise SystemExit(main())
