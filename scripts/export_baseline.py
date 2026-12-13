"""Export reviewed development partitions; never open original test Parquet."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import zipfile

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from kiln_monitor.audit import CLASSES, parse_name, parse_obb


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export(root, split_dir, destination):
    report = json.loads((split_dir/'split_report.json').read_text(encoding='utf-8'))
    review = json.loads((split_dir/'review.json').read_text(encoding='utf-8'))
    split_path = split_dir/'split_manifest.csv'
    digest = sha(split_path)
    if digest != report['split_manifest_sha256'] or digest != review['split_manifest_sha256']:
        raise ValueError('Split content changed since generation/review')
    if not review.get('image_space_baseline_approved'):
        raise ValueError('Split has not passed image-space baseline review')
    if destination.exists():
        raise ValueError('Export already exists; preserve it rather than overwrite')
    with split_path.open(newline='', encoding='utf-8') as stream:
        rows = {r['image_name']: r for r in csv.DictReader(stream) if r['partition'] in ('train','val')}
    for name, row in rows.items():
        parse_name(name)
        if row['split'] not in ('train','val'):
            raise ValueError('Original test content cannot be exported for development')
    manifest = json.loads((root/'artifacts/dataset_manifest.json').read_text())
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.part')
    found = set()
    per_class = {c: [] for c in CLASSES}
    positives = []
    index = io.StringIO(newline='')
    writer = csv.writer(index)
    writer.writerow(['image_name','partition','source_split','state_iso','box_count','image_sha256'])
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED) as archive:
        for source in ('train','val'):
            item = next(f for f in manifest['files'] if f'/{source}/' in f['path'])
            print(f'Exporting selected images from {source}', flush=True)
            with pq.ParquetFile(root/item['path']) as parquet:
                for batch in parquet.iter_batches(batch_size=128, columns=['image_name','image','yolo_obb_label']):
                    for record in batch.to_pylist():
                        name = record['image_name']
                        row = rows.get(name)
                        if row is None:
                            continue
                        if row['split'] != source or name in found:
                            raise ValueError('Duplicate or inconsistent source name')
                        image_digest = hashlib.sha256(record['image']).hexdigest()
                        if image_digest != row['image_sha256']:
                            raise ValueError(f'Image changed since audit: {name}')
                        classes = set(parse_obb(line)[0] for line in record['yolo_obb_label'])
                        partition = row['partition']
                        archive.writestr(f'images/{partition}/{name}', record['image'])
                        archive.writestr(f'labels/{partition}/{Path(name).stem}.txt', '\n'.join(record['yolo_obb_label'])+'\n' if record['yolo_obb_label'] else '')
                        writer.writerow([name, partition, source, row['state_iso'], len(record['yolo_obb_label']), image_digest])
                        if partition == 'train' and classes:
                            positives.append(name)
                            for c in classes:
                                per_class[c].append(name)
                        found.add(name)
        if found != set(rows):
            raise ValueError(f'Missing {len(set(rows)-found)} selected images')
        rng = random.Random(42)
        smoke = set()
        for c in CLASSES:
            if not per_class[c]:
                raise ValueError(f'No training examples for {CLASSES[c]}')
            smoke.add(rng.choice(sorted(per_class[c])))
        remaining = sorted(set(positives)-smoke)
        smoke.update(rng.sample(remaining, min(16-len(smoke),len(remaining))))
        archive.writestr('overfit.txt', ''.join(f'./images/train/{name}\n' for name in sorted(smoke)))
        names = 'names:\n  0: CFCBK\n  1: FCBK\n  2: Zigzag\n'
        archive.writestr('data.yaml', 'train: images/train\nval: images/val\n'+names)
        archive.writestr('overfit.yaml', 'train: overfit.txt\nval: overfit.txt\n'+names)
        archive.writestr('development_index.csv', index.getvalue())
        provenance = {'dataset_revision': manifest['revision'], 'split_manifest_sha256': digest,
                      'partition_counts': {p: sum(r['partition']==p for r in rows.values()) for p in ('train','val')},
                      'overfit_train_tiles': len(smoke), 'test_exported': False,
                      'label_policy': 'Original normalised quadrilaterals retained; pinned Ultralytics fits rectangles internally.',
                      'georeferencing': 'Unverified source footprints; image-space baseline only.',
                      'licence': 'Noncommercial SentinelKilnDB; HF CC BY-NC 4.0, upstream README CC BY-NC-SA 4.0 discrepancy unresolved.'}
        archive.writestr('dataset_provenance.json', json.dumps(provenance, indent=2)+'\n')
    temporary.replace(destination)
    checksum = {'archive': destination.name, 'bytes': destination.stat().st_size, 'sha256': sha(destination)}
    destination.with_suffix('.json').write_text(json.dumps(checksum, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(checksum, indent=2))
    return checksum


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, default=ROOT/'artifacts/spatial_v2')
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/baseline/dataset.zip')
    args = parser.parse_args()
    export(ROOT, args.split_dir, args.output)
