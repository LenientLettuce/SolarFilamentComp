"""Build a standalone local/Kaggle best-existing-drawing training experiment."""
from pathlib import Path
import hashlib
import json
import textwrap

import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]
TARGET=Path(__file__).with_name('Filament_Best_Drawing_Training.ipynb')
PIPELINE_FILES=['__init__.py','data.py','models.py','train.py','cache.py','crops.py',
                'annotation_policy.py','bce_targets.py','metrics.py','components.py','predict.py',
                'evaluate.py','report.py','submission.py','inference_settings.py','bridge_postprocessing.py']

CONFIG=r'''
from pathlib import Path
import os, sys, json, time, hashlib, importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display, Image

DATA_ROOT_OVERRIDE = None       # folder containing train/ and test/; auto-discover locally / on Kaggle
RUN_DIR_OVERRIDE = None         # existing COMPLETE run to reopen; otherwise creates a fresh timestamped run
DATA_FRACTION = 1.0             # fraction of original training AND validation filename cohorts
SEED = 42
TUNING_FRACTION = 0.5           # split the original validation cohort into tune / untouched holdout

# Current Pipeline.ipynb architecture, loss, optimizer and LR schedule.
BASE_CHANNELS = 40
CAT_CHANNELS = 40
LEVELS = 4
NUM_EPOCHS = 200
MAX_TRAINING_MINUTES = 180       # training only; cache/inference/tuning are additional
BATCH_SIZE = 64 if torch.cuda.device_count() >= 2 else 8  # global; reduce for available VRAM
LOSS = 'bce_soft_iou'            # 0.2 BCE + 0.8 per-tile Soft IoU, smooth 0.5, equal head mean
LEARNING_RATE = 2e-4
LR_SCHEDULE = 'cyclic'
CLR_MIN_LR = 2e-4
CLR_MAX_LR = 1.5e-3
CLR_HALF_CYCLE_EPOCHS = 2.0
NEGATIVE_TILE_RATIO = 0.0
COMPILE_MODEL = torch.cuda.is_available() and importlib.util.find_spec('triton') is not None
COMPILE_LOSS = False
COMPILE_MODE = 'default'
FUSED_ADAM = torch.cuda.is_available()
USE_DDP = torch.cuda.device_count() >= 2 and torch.distributed.is_nccl_available()
NUM_WORKERS = 0                 # safe in Windows notebooks; increase on Linux if useful

# Fresh optional comparator uses these same settings, with production ratio2 labels.
RUN_PIPELINE_BASELINE = False    # True trains TWO models sequentially, each with its own time budget

TTA = True                      # identity + horizontal + vertical; seeded crops and Hann blending
SEED_BUDGET = 32
INFERENCE_BATCH_SIZE = 4
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MIN_AREAS = [0, 25, 50, 100, 200, 250, 400, 475, 800, 1200, 1600, 2400]
CLOSE_RADII = [0, 1, 2, 3]
FINE_SEARCH = True
BOOTSTRAPS = 2000
EXAMPLES = 3                    # worst holdout images, every original annotator shown separately
SMOKE_TEST = False              # True: tiny cohort, 1 batch/epoch, tiny model; NOT a performance result

torch.set_num_threads(4)
assert 0 < DATA_FRACTION <= 1 and 0 < TUNING_FRACTION < 1
assert BATCH_SIZE > 0 and NUM_EPOCHS > 0
'''

BOOTSTRAP=r'''
def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def find_dataset():
    if DATA_ROOT_OVERRIDE is not None:
        found = [Path(DATA_ROOT_OVERRIDE).expanduser().resolve()]
    elif Path('/kaggle/input').is_dir():
        found = sorted({p.parent.parent for p in Path('/kaggle/input').rglob(
            'MAGFiLO_1.0_Annotations_kaggle2026_train.json') if (p.parent/'train_images').is_dir()})
    else:
        found = [p/'MAGFiLO_1.0_Kaggle_2026' for p in (Path.cwd(), *Path.cwd().parents)
                 if (p/'MAGFiLO_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json').is_file()][:1]
    if len(found) != 1:
        raise ValueError(f'Set DATA_ROOT_OVERRIDE to one MAGFiLO dataset root. Found: {found}')
    path = found[0]
    if not (path/'train/train_images').is_dir():
        raise FileNotFoundError(path/'train/train_images')
    return path


DATA_ROOT = find_dataset()
local_repo = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p/'Pipeline.ipynb').is_file()), None)
default_output = Path('/kaggle/working/best_drawing_runs') if Path('/kaggle/working').is_dir() else (
    local_repo/'tests/best_drawing_runs' if local_repo else Path.cwd()/'best_drawing_runs')
RUN_DIR = Path(RUN_DIR_OVERRIDE).expanduser().resolve() if RUN_DIR_OVERRIDE else (
    default_output / time.strftime(('smoke_' if SMOKE_TEST else 'best_drawing_') + '%Y%m%d_%H%M%S')).resolve()
RUN_DIR.mkdir(parents=True, exist_ok=True)

# Private snapshot: one path hook lets unmodified pipeline.train workers read
# derived labels, including their DDP children. Production pipeline files stay untouched.
sources = dict(PIPELINE_SOURCES)
original_line = 'ANNOTATION_PATH = DATASET_ROOT / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"'
replacement = 'ANNOTATION_PATH = Path(os.environ.get("FILAMENT_ANNOTATION_PATH", DATASET_ROOT / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"))'
assert sources['data.py'].count(original_line) == 1
sources['data.py'] = sources['data.py'].replace(original_line, replacement)
SNAPSHOT_HASH = canonical_hash(dict(pipeline=sources, experiment=EXPERIMENT_SOURCE))
RUNTIME_DIR = RUN_DIR / ('runtime_' + SNAPSHOT_HASH[:12])
for filename, source in sources.items():
    target = RUNTIME_DIR/'pipeline'/filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_text(encoding='utf-8') != source:
        raise ValueError(f'Runtime snapshot was modified: {target}')
    target.write_text(source, encoding='utf-8')
(RUNTIME_DIR/'best_drawing_experiment.py').write_text(EXPERIMENT_SOURCE, encoding='utf-8')

if 'pipeline' in sys.modules and Path(sys.modules['pipeline'].__file__).resolve().parent != (RUNTIME_DIR/'pipeline').resolve():
    raise RuntimeError('A different pipeline is already imported. Restart the notebook kernel and run from the top.')
annotation_path = DATA_ROOT/'train/MAGFiLO_1.0_Annotations_kaggle2026_train.json'
os.environ.update(FILAMENT_DATA_ROOT=str(DATA_ROOT), FILAMENT_ANNOTATION_PATH=str(annotation_path),
                  FILAMENT_OUTPUT_ROOT=str(RUN_DIR))
sys.path.insert(0, str(RUNTIME_DIR))
import best_drawing_experiment as experiment

CONFIG = dict(run_dir=str(RUN_DIR), runtime_dir=str(RUNTIME_DIR),
    data_root=str(DATA_ROOT), annotation_path=str(annotation_path),
    cache_dir=str((Path('/tmp/solar_best_drawing_cache')/RUN_DIR.name) if Path('/kaggle/working').is_dir() else RUN_DIR/'cache'),
    original_split=REFERENCE_SPLIT, pipeline_source_sha256=SNAPSHOT_HASH,
    data_fraction=DATA_FRACTION, seed=SEED, tune_fraction=TUNING_FRACTION,
    base_channels=BASE_CHANNELS, cat_channels=CAT_CHANNELS, levels=LEVELS,
    epochs=NUM_EPOCHS, max_training_minutes=MAX_TRAINING_MINUTES, batch_size=BATCH_SIZE,
    loss=LOSS, learning_rate=LEARNING_RATE, lr_schedule=LR_SCHEDULE,
    clr_min_lr=CLR_MIN_LR, clr_max_lr=CLR_MAX_LR, clr_half_cycle_epochs=CLR_HALF_CYCLE_EPOCHS,
    neg_ratio=NEGATIVE_TILE_RATIO, compile_model=COMPILE_MODEL, compile_loss=COMPILE_LOSS,
    compile_mode=COMPILE_MODE, fused_adam=FUSED_ADAM, ddp=USE_DDP, num_workers=NUM_WORKERS,
    tta=TTA, seed_budget=SEED_BUDGET, inference_batch_size=INFERENCE_BATCH_SIZE,
    thresholds=THRESHOLDS, min_areas=MIN_AREAS, close_radii=CLOSE_RADII,
    fine_search=FINE_SEARCH, bootstraps=BOOTSTRAPS, examples=EXAMPLES,
    max_batches=None, max_train_tiles=None, max_val_tiles=None)
if SMOKE_TEST:
    CONFIG.update(data_fraction=0.01, base_channels=2, cat_channels=2, levels=2,
                  epochs=1, max_training_minutes=None, batch_size=2, compile_model=False,
                  compile_loss=False, ddp=False, max_batches=1, max_train_tiles=4, max_val_tiles=4,
                  thresholds=[0.5], min_areas=[0, 250], close_radii=[0], fine_search=False,
                  bootstraps=20, examples=1)
VARIANTS = ['pipeline_baseline', 'best_drawing'] if RUN_PIPELINE_BASELINE else ['best_drawing']
print('Runtime:', RUNTIME_DIR)
print('Dataset:', DATA_ROOT)
print('Outputs:', RUN_DIR)
display(pd.Series({k:v for k,v in CONFIG.items() if k != 'original_split'}, name='Experiment configuration').to_frame())
'''


def build():
    cells=[]
    def md(text):
        cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))
    def code(text):
        cells.append(nbf.v4.new_code_cell(textwrap.dedent(text).strip()))
    md('''
    # Train UNet3+ on one best existing drawing per training image

    Select one **original, complete drawing** for each training JPEG using the
    training annotators' pooled strict PQ against one another, including self
    comparisons. Train a fresh model with the current pipeline's cache, dense
    256px crops, augmentations, architecture, deep supervision, loss, Adam,
    cyclical LR, AMP, compilation and optional DDP.

    **No validation labels participate in training-drawing selection.** Keep the
    repository's training/validation boundary, then split validation into tuning
    and untouched holdout files. Checkpoint selection uses tuning tile Dice,
    matching the pipeline; postprocessing uses tuning full-frame PQ. Final
    metrics use every original holdout drawing separately.

    This notebook runs locally or on Kaggle with only the MAGFiLO dataset and
    normal pipeline dependencies (PyTorch, NumPy, pandas, OpenCV, pycocotools,
    Pillow, matplotlib, tqdm). Pipeline and experiment sources are embedded.
    Run all cells in order in a fresh kernel. Set `SMOKE_TEST=True` for a quick
    wiring check; those tiny-model results are not model-quality measurements.
    ''')
    code(CONFIG)
    md('''
    ## Isolated runtime and data discovery

    The source snapshot is recorded by hash. A private annotation-path hook lets
    fresh training workers load the derived COCO file; the production package
    and original dataset are not edited. The embedded file-disjoint split is
    the same split used in the repository when this notebook was built.
    ''')
    sources={name:(ROOT/'pipeline'/name).read_text(encoding='utf-8') for name in PIPELINE_FILES}
    runtime=(ROOT/'tests/best_drawing_experiment.py').read_text(encoding='utf-8')
    split=json.loads((ROOT/'splits/split_by_file.json').read_text())
    code('PIPELINE_SOURCES = '+repr(sources)+'\n\nEXPERIMENT_SOURCE = '+repr(runtime)+'\n\nREFERENCE_SPLIT = '+repr(split))
    code(BOOTSTRAP)
    md('''
    ## Training-only drawing selection and small-filament audit

    For each training image, score every complete drawing as a prediction
    against every original drawing of that image. Preserve individual filament
    instances: strict one-to-one IoU > 0.5, with unmatched instances counted as
    FP/FN. Choose one drawing per image to maximize **global pooled PQ**, using
    fractional optimization rather than averaging per-image PQ. Ties are
    resolved by sorted drawing ID.

    Derived training data contains one drawing per selected training image;
    tuning and holdout image/annotation records remain exactly original.
    Do not apply the ratio2 label policy again to the selected drawings.

    The audit compares selected 100–499px instance counts with the mean/min/max
    of original drawings. Annotation appearances are not unique physical
    filaments. Choosing a representative drawing can discard genuine filaments
    marked by only one annotator; inspect this audit before interpreting gains.
    ''')
    code('''
    manifest = experiment.prepare_experiment(CONFIG)
    print('Cohort:', {key:len(value) for key,value in manifest['scope'].items()})
    print('Training-selection oracle PQ:', manifest['selection_reference']['pq'])
    print('Small instances: selected =', manifest['small_selected_drawings'],
          '; sum of original per-image drawing means =', manifest['small_original_mean_drawings'])
    candidates = pd.read_csv(RUN_DIR/'data/drawing_candidates.csv')
    retention = pd.read_csv(RUN_DIR/'data/small_filament_retention.csv')
    display(candidates[candidates.selected].head(15))
    display(retention.sort_values('change_vs_mean_drawings').head(20))
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(retention.change_vs_mean_drawings, bins=25, color='#287fa5')
    ax.axvline(0, color='gray', linestyle='--')
    ax.set(xlabel='Selected minus original mean number of 100–499px instances', ylabel='Training images',
           title='Effect of drawing selection on small-filament annotation counts')
    fig.tight_layout(); fig.savefig(RUN_DIR/'small_filament_retention.png', dpi=150); plt.show()
    ''')
    md('''
    ## Fresh pipeline training

    Defaults match `Pipeline.ipynb`: base/cat 40, four levels, projection-first
    fusion, native BatchNorm, deep supervision, 0.2 BCE + 0.8 Soft IoU, Adam and
    triangular CLR 2e-4 → 1.5e-3 → 2e-4. Batch size defaults to 8 on one GPU and
    global 64 on multiple GPUs; adjust it for VRAM. No additional hard-negative
    sampling or architecture changes are introduced by this experiment.

    The 180-minute soft training budget finishes the current CLR cycle, as in
    the pipeline. Cache construction, full-frame inference and PQ tuning take
    additional time. A COMPLETE run can be reopened with `RUN_DIR_OVERRIDE`;
    the pipeline trainer does not resume incomplete optimizer state.

    Optional `RUN_PIPELINE_BASELINE=True` trains a fresh ratio2-policy baseline
    using the same settings, split and separate time budget. It retains the
    original per-drawing sample multiplicity, so equal epochs would not mean
    equal optimizer updates; compare recorded updates and elapsed training time.
    The historical Current_Best_Model is not a controlled baseline for a new
    loss/schedule or tuning/holdout split.
    ''')
    code('''
    checkpoints = {}
    for variant in VARIANTS:
        print('Training:', variant)
        checkpoints[variant] = experiment.run_training(manifest, variant)
        history = pd.read_csv(RUN_DIR/variant/'training_history.csv')
        display(history.tail())
        from pipeline.report import training_curves
        figure_dir = RUN_DIR/variant/'training_figures'
        figure_dir.mkdir(exist_ok=True)
        display(Image(filename=str(training_curves(RUN_DIR/variant/'training_history.csv', figure_dir))))
    ''')
    md('''
    ## Full-frame inference, postprocessing tuning, and final holdout evaluation

    Reuse the production seeded component selector, up to 32 extra centered
    crops, original/horizontal/vertical TTA and Hann blending. Score complete
    native-resolution frames, including missed filaments outside selected crops.

    A coarse PQ sweep plus a local fine search chooses threshold, minimum area
    and closing **on tuning files only**. Holdout reports raw threshold 0.5,
    fixed threshold 0.65 with 250px area filtering, and independently tuned
    postprocessing. Keep all original annotator instances; no fragment unions
    are used in official model PQ. The selected holdout score is independently
    checked against `pipeline.evaluate.score`.

    Reports include pooled PQ/SQ/RQ, TP/FP/FN, image-bootstrap PQ intervals,
    100–499px GT recall, per-GT match/coverage, per-prediction best IoU (including
    zeros), size charts, and worst-image plots for every annotator. All models
    use the same untouched holdout; do not retune after inspecting its results.
    ''')
    code('''
    reports = []
    for variant in VARIANTS:
        report = experiment.evaluate(manifest, variant)
        reports.append(report)
    performance = pd.concat(reports, ignore_index=True)
    performance.to_csv(RUN_DIR/'performance_comparison.csv', index=False)
    display(performance[['variant', 'postprocessing', 'pq', 'pq_bootstrap_95_ci',
                         'tp', 'fp', 'fn', 'small_100_499_total', 'small_100_499_matched',
                         'small_100_499_recall', 'predictions', 'threshold', 'min_area', 'close_px']])
    for variant in VARIANTS:
        figures = RUN_DIR/variant/'evaluation/holdout_tuned'
        display(Image(filename=str(figures/'holdout_size_diagnostics.png')))
        print(variant, 'worst-image examples:', figures)
    ''')
    md('''
    ## Saved artifacts

    - `data/drawing_candidates.csv`: every training candidate and its selected flag.
    - `data/selected_training_drawings.json`: one selected original drawing ID per training file.
    - `data/small_filament_retention.csv`: audit of small annotations retained/lost by selection.
    - `<variant>/best_model.pth`: standard pipeline-loadable weights with experiment provenance.
    - `<variant>/evaluation/best_postprocess.json`: tuning-selected settings, reusable with `pipeline.predict`.
    - `<variant>/evaluation/holdout_summary.csv` and `holdout_tuned/`: final original-label performance and plots.
    - `performance_comparison.csv`: all variants and postprocessing choices.

    A gain shows improved performance against held-out annotation drawings.
    It does not by itself establish that the selected drawings are physically
    more complete or that rare small filaments were preserved.
    ''')
    for i,cell in enumerate(cells):
        cell['id']=hashlib.sha256((str(i)+cell.source).encode()).hexdigest()[:12]
    book=nbf.v4.new_notebook(cells=cells,metadata=dict(
        kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python'),
        best_drawing_experiment=dict(version=1,pipeline_sources_sha256=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest())))
    nbf.validate(book)
    for i,cell in enumerate(book.cells):
        if cell.cell_type=='code':
            compile(cell.source,f'notebook-cell-{i}','exec')
    nbf.write(book,TARGET)
    print(TARGET)


if __name__=='__main__':
    build()
