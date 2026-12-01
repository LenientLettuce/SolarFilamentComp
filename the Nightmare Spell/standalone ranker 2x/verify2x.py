"""Check the published model, every gallery image, and fresh active inference."""
from ranker2x import *
import importlib.util
import re
from pipeline import data


def main():
    manifest=read_json(MANIFEST);verify_dependencies()
    selection=read_json(OUT/'selection.json')
    report=read_json(OUT/'report/validation_report.json')
    assert sha256(OUT/'ranker.pth')==selection['checkpoint_sha256']==report['provenance']['checkpoint_sha256']
    assert sha256(OUT/'selection.json')==report['provenance']['selection_sha256']
    cohorts=[manifest[k] for k in ('fitting_files','checkpoint_files','calibration_files','validation_files')]
    assert list(map(len,cohorts))==[500,50,51,106]
    assert len(set().union(*(set(v) for v in cohorts)))==707
    assert len(report['gallery'])==106 and len({r['filename'] for r in report['gallery']})==106
    assert set(r['filename'] for r in report['gallery'])==set(manifest['validation_files'])
    assert len(report['examples'])==9
    gallery=(OUT/'report/gallery.html').read_text(encoding='utf-8')
    for link in re.findall(r'(?:src|href)="([^"]+)"',gallery):
        assert (OUT/'report'/link).is_file(),link
    spec=importlib.util.spec_from_file_location('nightmare_active_2x',HERE.parent/'inference.py')
    entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
    predictor=entry.NightmarePredictor()
    assert predictor.mixed_model=='standalone_ranker_2x'
    assert sum(parameter_count(m) for m in predictor.standalone.helper.models)==780820
    name=manifest['validation_files'][0]
    actual=predictor.predict(data.load_gray(data.TRAIN_IMAGES/name))
    actual=[dict(size=m['size'],counts=m['counts'].decode('ascii')) for m in actual]
    expected=read_json(OUT/'report/predictions.json')[name]
    assert actual==expected,'Fresh active inference does not match reported native RLE masks.'
    print(f'Verified 780,820 parameters, all 106 gallery images and fresh active inference: {name}, {len(actual)} exact masks.',flush=True)


if __name__=='__main__':
    main()
