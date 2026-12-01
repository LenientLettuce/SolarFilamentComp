"""Verify the active entry point against the frozen report with fresh GPU inference."""
from runtime import *
import importlib.util
import re
from MOAB.routing_backend import sha256
from MOAB.storage import write_json
from pipeline import data


def main():
    manifest=read_json(OUT/'manifest.json')
    selection=read_json(OUT/'selection.json')
    report=read_json(OUT/'report/validation_report.json')
    for path,expected in selection['dependencies'].items():
        assert sha256(path)==expected,path
    assert sha256(OUT/'selection.json')==report['provenance']['selection_sha256']
    assert set(manifest['calibration_files']).isdisjoint(manifest['evaluation_files'])
    assert report['calibration_images']==report['evaluation_images']==53
    assert len(report['examples'])==9
    gallery=(OUT/'report/gallery.html').read_text(encoding='utf-8')
    for link in re.findall(r'(?:src|href)="([^"]+)"',gallery):
        assert (OUT/'report'/link).is_file(),link
    spec=importlib.util.spec_from_file_location('nightmare_active',HERE.parent/'inference.py')
    entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
    predictor=entry.NightmarePredictor()
    assert predictor.combined is not None,'Active entry point is not the calibrated combined pipeline.'
    assert predictor.combined.config==selection['config']
    name=manifest['evaluation_files'][0]
    masks=predictor.predict(data.load_gray(data.TRAIN_IMAGES/name))
    actual=[dict(size=m['size'],counts=m['counts'].decode('ascii')) for m in masks]
    expected=read_json(OUT/'report/combined_predictions.json')[name]
    assert actual==expected,'Fresh active inference does not reproduce reported masks.'
    write_json(OUT/'runtime_verification.json',dict(verified_file=name,instances=len(masks),
        exact_fresh_active_rle_match=True,all_frozen_dependency_hashes_match=True,
        calibration_evaluation_disjoint=True,all_gallery_links_exist=True,walkthroughs=9,
        active_entry_point_sha256=sha256(HERE.parent/'inference.py'),
        active_config_sha256=sha256(HERE.parent/'active_inference.json')))
    print(f'Verified fresh active inference: {name}, {len(masks)} exact RLE masks; dependency hashes and gallery intact.',flush=True)


if __name__=='__main__':
    main()
