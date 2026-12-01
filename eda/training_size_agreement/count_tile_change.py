"""Count default positive training crops before/after the one-to-one policy."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.annotation_policy import prepare_training_annotations
from pipeline.cache import rasterize_segmentation
from pipeline.crops import DenseCropPlanner
from pipeline.data import ANNOTATION_PATH, CACHE_DIR, SPLIT_PATH


def count(annotations, drawing):
    h, w = drawing['height'], drawing['width']
    union = np.zeros((h, w), np.uint8)
    objects = []
    for a in annotations:
        mask = rasterize_segmentation(a['segmentation'], h, w)
        union |= mask
        y, x = np.nonzero(mask)
        if len(y):
            objects.append(dict(mask=mask, area=int(mask.sum()),
                                box=(int(y.min()), int(x.min()), int(y.max()+1), int(x.max()+1))))
    selected, _ = DenseCropPlanner().training_coords(objects, union)
    return Counter(selected.values()), set(selected)


def main():
    original = json.loads(ANNOTATION_PATH.read_bytes())
    files = json.loads(SPLIT_PATH.read_text())['train']
    # Reproduce the exact pre-change split/merge policy from the checked-in source.
    source = subprocess.check_output(['git', 'show', 'HEAD:pipeline/annotation_policy.py'], cwd=ROOT, text=True)
    old_namespace = {}
    exec(compile(source, 'previous_annotation_policy.py', 'exec'), old_namespace)
    assert old_namespace['VERSION'] == 'ratio2-canonical-v1'
    before, _ = old_namespace['apply_policy'](original, files)
    path, _ = prepare_training_annotations(ANNOTATION_PATH, files, CACHE_DIR)
    after = json.loads(path.read_text())
    by_side = []
    for data in (before, after):
        grouped = defaultdict(list)
        for a in data['annotations']:
            grouped[str(a['image_id'])].append(a)
        by_side.append(grouped)
    rows = []
    drawings = [d for d in original['images'] if d['file_name'] in files]
    for index, drawing in enumerate(drawings):
        did = str(drawing['id'])
        aa, bb = by_side[0][did], by_side[1][did]
        same = sorted(aa, key=lambda a:str(a['id'])) == sorted(bb, key=lambda a:str(a['id']))
        ca, sa = count(aa, drawing)
        cb, sb = (ca, sa) if same else count(bb, drawing)
        rows.append(dict(file_name=drawing['file_name'], drawing_id=did,
            changed_annotations=not same, before=len(sa), after=len(sb),
            removed_coordinates=len(sa-sb), added_coordinates=len(sb-sa),
            before_grid=ca['grid'], after_grid=cb['grid'],
            before_extra=len(sa)-ca['grid'], after_extra=len(sb)-cb['grid']))
        if (index+1) % 100 == 0:
            print(f'Counted {index+1}/{len(drawings)} drawings', flush=True)
    out = Path(__file__).resolve().parent
    with (out/'tile_change_by_drawing.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {key: sum(r[key] for r in rows) for key in (
        'before','after','removed_coordinates','added_coordinates','before_grid','after_grid','before_extra','after_extra')}
    summary.update(training_files=len(files), drawings=len(drawings), tile_size=256,
                   neg_ratio=0, baseline_policy=old_namespace['VERSION'],
                   current_policy=after['annotation_policy']['version'],
                   net_removed=summary['before']-summary['after'],
                   percent_removed=100*(summary['before']-summary['after'])/summary['before'])
    assert summary['net_removed'] == summary['removed_coordinates']-summary['added_coordinates']
    (out/'tile_change_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
