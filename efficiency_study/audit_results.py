"""Check completed study coverage and the user's data/channel constraints."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    manifest=json.loads((HERE/'data_manifest.json').read_text())
    assert manifest['fraction']==.1
    assert manifest['cache_build']['skipped_sources']==0
    assert set(manifest['selected_files']['train']).isdisjoint(manifest['selected_files']['val'])
    assert {k:len(v) for k,v in manifest['sample_ids'].items()}=={'train':1790,'val':209}
    cases=[]
    for path in (HERE/'results').glob('*.json'):
        result=json.loads(path.read_text())
        if 'training_median_ms' not in result:continue
        assert 0<result['config'][0]<=20 and 0<result['config'][1]<=20
        assert result['finite_gradients'] and result['batch']==2
        assert len(result['training_ms'])==3
        assert result['training_median_ms']>0
        if 'grad_scaler_before' in result:
            assert result['grad_scaler_before']==result['grad_scaler_after']
        cases.append(path.name)
    assert len(cases)==14, cases
    variants=['reference20','narrow20_12','project_first20','combined20_12']
    for name in variants:
        learning=json.loads((HERE/'results'/(name+'.learning.json')).read_text())
        assert len(learning['history'])==3
        assert all(h['train_tiles']==1790 and h['validation']['tiles']==209 for h in learning['history'])
        frames=json.loads((HERE/'results'/(name+'.frames.json')).read_text())
        assert frames['file_count']==11
        assert {r['file'] for r in frames['files']}==set(manifest['selected_files']['val'])
        assert sum(r['selected_tiles'] for r in frames['files'])==547
        assert (HERE/'results'/(name+'.experimental.pth')).exists()
    assert json.loads((HERE/'results'/'native_bn_parity.json').read_text())['passed']
    for kind,count in [('eager',8),('compiled',4),('learn',4),('frames',4)]:
        status=json.loads((HERE/'logs'/(kind+'_status.json')).read_text())
        assert len(status)==count and all(r['exit_code']==0 for r in status)
    result=dict(passed=True,benchmark_cases=sorted(cases),learning_runs=4,epochs_per_run=3,
                full_frame_runs=4,files_per_frame_run=11,selected_tiles_per_frame_run=547,
                fraction=.1,max_base_or_cat=20,fresh_cache_sources=manifest['cache_build']['built_sources'])
    (HERE/'results'/'audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
