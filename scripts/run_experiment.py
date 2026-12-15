"""Run one remaining development-only comparison when free GPU is available.

The reported Bihar test belongs to the previously frozen baseline. Any new run
is exploratory and must not reuse Bihar as a fresh unbiased final evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from kiln_monitor.audit import CLASSES

ARCHIVE_SHA256 = 'e178abd10180a95b47dfaa87a4034ab6f78bf5deb61de74812d6a29018bcd37f'
RECIPES = {
    'input_512': {'model': 'yolo11n-obb.pt', 'imgsz': 512},
    'model_small': {'model': 'yolo11s-obb.pt', 'imgsz': 256},
    'imbalance_sampling': {'model': 'yolo11n-obb.pt', 'imgsz': 256},
    'alternative_yolov8': {'model': 'yolov8n-obb.pt', 'imgsz': 256},
}


def extract_development(archive_path, destination):
    if hashlib.sha256(Path(archive_path).read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError('Development archive differs from frozen split')
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination) or 'test' in Path(member.filename).parts:
                raise ValueError('Unsafe or protected test member in archive')
        archive.extractall(destination)


def sampling_list(image_dir, label_dir, output, seed):
    """Sample a fixed number of training images; validation stays untouched."""
    paths = sorted(Path(image_dir).glob('*.png'))
    if not paths:
        raise ValueError('No training PNGs found')
    categories=[]
    counts={cid: 0 for cid in range(3)}
    for image in paths:
        ids={int(line.split()[0]) for line in (Path(label_dir)/(image.stem+'.txt')).read_text().splitlines() if line.strip()}
        categories.append(ids)
        for cid in ids:
            counts[cid]+=1
    # Preserve negative-image weight 1; cap rare-class oversampling at 5.
    largest=max(counts.values())
    weights=[max([1.0]+[min(5.0,(largest/max(counts[cid],1))**0.5) for cid in ids]) for ids in categories]
    selected=random.Random(seed).choices(paths,weights=weights,k=len(paths))
    Path(output).write_text('\n'.join(str(p.resolve()) for p in selected)+'\n',encoding='utf-8')
    return {'image_count':len(paths),'class_image_support':counts,'sampling':'replacement, capped inverse-square-root frequency', 'seed':seed}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',choices=RECIPES,required=True)
    parser.add_argument('--archive',default=str(ROOT/'artifacts/baseline/dataset.zip'))
    parser.add_argument('--work',default=str(ROOT/'artifacts/experiments'))
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU available. No training started; use the same pinned Colab/Kaggle environment.')
    import ultralytics
    if ultralytics.__version__ != '8.3.228' or torch.__version__.split('+')[0] != '2.8.0':
        raise RuntimeError('Use the pinned GPU environment')
    from ultralytics import YOLO
    work=Path(args.work)
    dataset=work/'development'
    extract_development(args.archive,dataset)
    # Locate the release exporter layout rather than assume the zip's root name.
    train_candidates=list(dataset.rglob('images/train'))
    if len(train_candidates)!=1:
        raise ValueError('Expected exactly one development images/train folder')
    data_root=train_candidates[0].parent.parent
    data={'path':str(data_root.resolve()),'train':'images/train','val':'images/val','names':CLASSES}
    sampling=None
    if args.experiment=='imbalance_sampling':
        train_list=data_root/'weighted_train.txt'
        sampling=sampling_list(data_root/'images/train',data_root/'labels/train',train_list,args.seed)
        data['train']=str(train_list.resolve())
    yaml_path=work/(args.experiment+'_data.yaml')
    yaml_path.write_text(yaml.safe_dump(data),encoding='utf-8')
    recipe=dict(RECIPES[args.experiment])
    pretrained=YOLO(recipe.pop('model'))
    weight_file=Path(pretrained.ckpt_path)
    weight_hash=hashlib.sha256(weight_file.read_bytes()).hexdigest()
    controls=json.loads((ROOT/'configs/experiments/augmentation_v1.json').read_text())
    fixed={k:v for k,v in controls['fixed'].items() if k not in ('model','imgsz','seed')}
    if __import__('os').environ.get('KILN_BATCH_OVERRIDE'):
        fixed['batch']=int(__import__('os').environ['KILN_BATCH_OVERRIDE'])
    overrides={k:0 for k in controls['augmentation_overrides']}
    overrides.update(hsv_h=0.0,hsv_s=0.0,hsv_v=0.0)
    run=work/f'{args.experiment}_seed{args.seed}'
    last_ckpt=run/'weights'/'last.pt'
    resuming=run.exists() and last_ckpt.is_file()
    if run.exists() and not resuming:
        raise ValueError('Experiment run already exists without resumable last.pt; preserve it rather than overwrite')
    start=time.perf_counter()
    if resuming:
        YOLO(str(last_ckpt)).train(resume=True,device=0)
    else:
        pretrained.train(data=str(yaml_path),project=str(work),name=run.name,device=0,
            seed=args.seed,**recipe,**fixed,**overrides)
    measured=YOLO(str(run/'weights/best.pt')).val(data=str(yaml_path),imgsz=recipe['imgsz'],device=0)
    record={'experiment':args.experiment,'seed':args.seed,'archive_sha256':ARCHIVE_SHA256,
        'pretrained_sha256':weight_hash,'torch':torch.__version__,'ultralytics':ultralytics.__version__,
        'gpu':torch.cuda.get_device_name(0),'sampling':sampling,'wall_seconds':time.perf_counter()-start,
        'metrics':{k:float(v) for k,v in measured.results_dict.items()},
        'framework_speed_ms_per_image':measured.speed,
        'per_class':{CLASSES[int(cid)]:{'AP50':float(measured.box.ap50[i]),
                     'AP50_95':float(measured.box.ap[i])} for i,cid in enumerate(measured.box.ap_class_index)},
        'test_policy':'Development-only exploratory follow-up. Bihar was already evaluated; no new final-test claim.'}
    (run/'experiment.json').write_text(json.dumps(record,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
