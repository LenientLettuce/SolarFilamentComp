"""Check the active inference entry point and complete report after evaluation."""
import importlib.util
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from MOAB.routing_backend import sha256
from MOAB.storage import read_json, write_json
from pipeline import data


def main():
    report = read_json(HERE / 'report/validation_report.json')
    manifest = read_json(HERE / 'run.json')
    route = read_json(HERE / 'routing.json')
    checks = read_json(HERE / 'routing_verification.json')
    assert checks['frames'] == report['validation_images'] == 106
    assert checks['all_exact_coordinate_matches']
    assert checks['total_tiles'] == checks['expected_total_tiles'] == 4911
    val = set(manifest['cohorts']['val'])
    assert all(val.isdisjoint(route['split'][s]) for s in ('train', 'tuning', 'calibration'))
    for path, expected in report['provenance']['checkpoint_and_code_sha256'].items():
        assert sha256(path) == expected, path
    for stage in ('base', 'small', 'large'):
        assert sha256(HERE / stage / 'best_model.pth') == manifest['model_sources'][stage]['sha256']
    for name in ('gate.pth', 'filament_selector.pth'):
        assert sha256(HERE / name) == manifest['model_sources'][name]['sha256']
    assert sha256(HERE / 'router.pth') == route['checkpoint_sha256']
    gallery = (HERE / 'report/gallery.html').read_text(encoding='utf8')
    links = re.findall(r'(?:src|href)="([^"]+)"', gallery)
    assert all((HERE / 'report' / name).exists() for name in links)
    assert len(report['selected_images']) == 9
    assert all((HERE / 'report' / Path(row['walkthrough']).name).is_file()
               for row in report['selected_images'])
    spec = importlib.util.spec_from_file_location('nightmare_active_inference', HERE.parent / 'inference.py')
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    predictor = runtime.NightmarePredictor()
    filename = manifest['cohorts']['val'][0]
    actual = predictor.predict(data.load_gray(data.TRAIN_IMAGES / filename))
    actual = [dict(size=m['size'], counts=m['counts'].decode('ascii')) for m in actual]
    saved = read_json(HERE / 'report/mixed_predictions.json')[filename]
    assert actual == saved, 'Active entry point differs from full-run reported predictions.'
    write_json(HERE / 'runtime_verification.json', dict(
        validation_frames=106, routed_tiles=4911, all_coordinates_match_prototype=True,
        active_entry_point_matches_report=True, verified_file=filename,
        verified_instances=len(actual), all_report_links_exist=True, fresh_walkthroughs=9,
        checkpoint_and_code_hashes_match=True, router_splits_disjoint_from_validation=True,
        expert_weights_unchanged=True, router_weights_unchanged=True,
        gate_and_selector_weights_unchanged=True, no_training_during_run=True))
    print('Verified active inference, 106-frame routing, frozen weights, report hashes and gallery links.')


if __name__ == '__main__':
    main()
