"""Build a NEW, isolated cache; never consume an existing repository cache."""
import json
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.data import ANNOTATION_PATH, TRAIN_IMAGES, fraction_subset, image_ids_for_files, load_coco
from pipeline.annotation_policy import prepare_training_annotations
from pipeline.cache import build_cache, default_cache_path, sample_ids_for_source_images

HERE = Path(__file__).resolve().parent


def main():
    split = json.loads((ROOT / 'splits/split_by_file.json').read_text())
    selected = {k: fraction_subset(split[k], .1, 42) for k in ('train', 'val')}
    assert not set(selected['train']) & set(selected['val'])
    # Unique run directory makes fresh-cache provenance explicit without deletion.
    target = HERE / 'data' / time.strftime('%Y%m%d_%H%M%S')
    target.mkdir(parents=True, exist_ok=False)
    coco = load_coco()
    ids = {k: image_ids_for_files(coco, selected[k]) for k in selected}
    annotation, policy = prepare_training_annotations(ANNOTATION_PATH, selected['train'], target, 'ratio2')
    cache = default_cache_path(target, annotation, dense_image_ids=ids['train'])
    assert not cache.exists()
    start = time.perf_counter()
    print('Building fresh cache:', cache, flush=True)
    summary = build_cache(annotation, TRAIN_IMAGES, cache, source_image_ids=ids['train'] + ids['val'],
                          dense_image_ids=ids['train'])
    assert summary['skipped_sources'] == 0
    samples = {k: sample_ids_for_source_images(cache, ids[k], only_positive=True) for k in ids}
    with sqlite3.connect(f'file:{cache.as_posix()}?mode=ro', uri=True) as con:
        assert con.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        actual = {r[0] for r in con.execute('SELECT DISTINCT source_file FROM sources')}
        assert actual == set(selected['train'] + selected['val'])
    result = dict(fraction=.1, seed=42, selected_files=selected,
                  original_file_counts={k: len(split[k]) for k in selected}, source_ids=ids,
                  sample_ids=samples, cache=str(cache), cache_build=summary,
                  build_seconds=time.perf_counter()-start, annotation_policy=policy,
                  positive_tiles={k: len(v) for k,v in samples.items()})
    (HERE / 'data_manifest.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ('positive_tiles','build_seconds','cache_build')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
