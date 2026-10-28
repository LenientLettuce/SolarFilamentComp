"""Update main notebook wiring and refresh the existing depth notebook snapshot."""
import ast
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    path=ROOT/'Pipeline.ipynb'
    notebook=json.loads(path.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        source=''.join(cell.get('source',[]))
        if 'BASE_CHANNELS =' in source and 'BATCH_NORM_BACKEND =' not in source:
            source=source.replace('LEARNING_RATE = 3e-4',
                'BATCH_NORM_BACKEND = "native"              # native CUDA BN; "cudnn" restores ordinary dispatch\nLEARNING_RATE = 3e-4')
            source=source.replace('if COMPILE_MODEL:\n    run_name',
                                  'run_name += f"_bn_{BATCH_NORM_BACKEND}"\nif COMPILE_MODEL:\n    run_name',1)
        if 'train.main([' in source and '"--batch-norm-backend"' not in source:
            source=source.replace('"--levels", str(LEVELS),',
                                  '"--levels", str(LEVELS), "--batch-norm-backend", BATCH_NORM_BACKEND,')
            source=source.replace('or checkpoint_meta.get("cat_channels") != CAT_CHANNELS',
                'or checkpoint_meta.get("batch_norm_backend", "cudnn") != BATCH_NORM_BACKEND\n            or checkpoint_meta.get("cat_channels") != CAT_CHANNELS')
        cell['source']=source.splitlines(keepends=True)
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')

    path=ROOT/'tests/Filament_UNet3Plus_Depth_Comparison.ipynb'
    if path.exists():
        notebook=json.loads(path.read_text(encoding='utf-8'))
        cell=notebook['cells'][3];source=''.join(cell['source'])
        assignment=ast.parse(source).body[0]
        assert isinstance(assignment,ast.Assign) and assignment.targets[0].id=='PIPELINE_SOURCES'
        sources={p.name:p.read_text(encoding='utf-8') for p in sorted((ROOT/'pipeline').glob('*.py'))}
        rest=''.join(source.splitlines(keepends=True)[assignment.end_lineno:])
        cell['source']=('PIPELINE_SOURCES = '+repr(sources)+'\n'+rest).splitlines(keepends=True)
        path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')


if __name__=='__main__':main()
