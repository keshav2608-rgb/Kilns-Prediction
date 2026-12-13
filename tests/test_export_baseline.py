import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.export_baseline import export, sha


class ExportTests(unittest.TestCase):
    def test_exports_development_only_and_preserves_quads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split_dir = root/'artifacts/spatial_v2'
            split_dir.mkdir(parents=True)
            payload = b'opaque-image-fixture'
            digest = hashlib.sha256(payload).hexdigest()
            selected = []
            sources = []
            original = '0 0.1 0.1 0.3 0.1 0.4 0.3 0.2 0.3'
            for split in ('train','val'):
                records = []
                for cls in range(3):
                    name = f'28.000{cls}_77.000{0 if split == "train" else 1}.png'
                    line = str(cls)+original[1:]
                    records.append({'image_name':name,'image':payload,'yolo_obb_label':[line]})
                    selected.append({'image_name':name,'split':split,'partition':split,
                                     'state_iso':'IN-UP','image_sha256':digest})
                path = root/f'data/{split}/{split}.parquet'
                path.parent.mkdir(parents=True)
                pq.write_table(pa.Table.from_pylist(records),path)
                sources.append({'path':path.relative_to(root).as_posix()})
            selected.append({'image_name':'26.0000_85.0000.png','split':'test','partition':'test',
                             'state_iso':'IN-BR','image_sha256':''})
            # Referencing a nonexistent original test file enforces development-only access.
            sources.append({'path':'data/test/test.parquet'})
            (root/'artifacts/dataset_manifest.json').write_text(json.dumps({'revision':'fixture','files':sources}))
            manifest = split_dir/'split_manifest.csv'
            with manifest.open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(selected[0]))
                writer.writeheader();writer.writerows(selected)
            checksum=sha(manifest)
            (split_dir/'split_report.json').write_text(json.dumps({'split_manifest_sha256':checksum}))
            review={'split_manifest_sha256':checksum,'image_space_baseline_approved':True}
            (split_dir/'review.json').write_text(json.dumps(review))
            target=root/'export.zip'
            export(root,split_dir,target)
            with zipfile.ZipFile(target) as archive:
                self.assertFalse(any('/test/' in n for n in archive.namelist()))
                self.assertEqual(archive.read('labels/train/28.0000_77.0000.txt').decode().strip(),original)
                self.assertNotIn('test:',archive.read('data.yaml').decode())
                self.assertFalse(json.loads(archive.read('dataset_provenance.json'))['test_exported'])
            with self.assertRaisesRegex(ValueError,'already exists'):
                export(root,split_dir,target)
            review['split_manifest_sha256']='changed'
            (split_dir/'review.json').write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError,'changed'):
                export(root,split_dir,root/'second.zip')
