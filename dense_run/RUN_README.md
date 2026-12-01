Frozen checkpoint evaluation and prediction

All scripts below are evaluation only. They do not create an optimizer, backpropagate,
or update weights or BatchNorm state. The source notebook is copied to
source_notebook.ipynb so later edits to the user's notebook do not change the harness.
The full findings are in EVALUATION_REPORT.md.

Run from D:/Habib/6.5th Sem/Kaggle/Solar/SolarFilamentComp using .venv/Scripts/python.exe.

1. Audit the labels and training crop selection:
   .venv/Scripts/python.exe dense_run/audit_data.py
   .venv/Scripts/python.exe dense_run/audit_annotation_conflict.py

2. Select the CLAHE scheduling configuration on tune files:
   .venv/Scripts/python.exe dense_run/evaluate_frozen.py selector

3. Cache tune probabilities (existing files are reused):
   .venv/Scripts/python.exe dense_run/evaluate_frozen.py cache --variants baseline overlap128 wide512 local64 --parts tune
   The baseline pass also saves its unrefined grid probabilities, without extra network work.

4. Tune thresholds/area/confidence and freeze choices BEFORE test scoring:
   .venv/Scripts/python.exe dense_run/evaluate_frozen.py tune --variants baseline grid overlap128 wide512 local64
   .venv/Scripts/python.exe dense_run/finalize_evaluation.py freeze
   Settings: 13 pixel thresholds (0.20 through 0.80 by 0.05), six minimum areas
   (1,8,25,50,100,200), three component mean-probability cutoffs (0,.65,.75).
   No final-mask morphological closing. The original notebook-search baseline is
   restricted to thresholds .3,.4,.5,.6,.7, areas 1,8,25,50, confidence 0.
   The frozen file also records tune-selected threshold/area-only and
   confidence/small-area ablations. Selection time is an audit timestamp;
   re-running freeze changes that timestamp. Preserve the original file for this run.

5. Cache test probabilities, then score the frozen choices:
   .venv/Scripts/python.exe dense_run/evaluate_frozen.py cache --variants baseline overlap128 wide512 local64 --parts test
   .venv/Scripts/python.exe dense_run/finalize_evaluation.py test
   Never tune settings based on the resulting test scores.

6. Generate context diagnostics and figures:
   .venv/Scripts/python.exe dense_run/audit_geometry.py
   .venv/Scripts/python.exe dense_run/reproduce_crop_metric.py
   .venv/Scripts/python.exe dense_run/analyze_errors.py
   .venv/Scripts/python.exe dense_run/write_report.py

7. Run evaluation-only correctness/performance checks:
   .venv/Scripts/python.exe dense_run/verify_evaluation.py
   .venv/Scripts/python.exe dense_run/benchmark_inference.py
   .venv/Scripts/python.exe dense_run/profile_inference.py
   Benchmarks are bounded, local RTX 4060 measurements. Do not run simultaneous
   GPU jobs while benchmarking. Quality experiments do not use BN folding,
   batched TTA, compiled inference or channels-last.

8. Run the tune-selected prediction pipeline on a local image:
   .venv/Scripts/python.exe dense_run/predict_saved.py --image MAGFiLO_1.0_Kaggle_2026/train/train_images/20110823120334Ch.jpeg --name example
   Outputs are under dense_run/predictions/. The NPZ stores float32 probability
   and integer instance labels; PNG stores the binary foreground mask; JSON
   stores selected settings, per-component confidence and refinement windows.
   The underlying baseline currently requires native dimensions divisible by 256.
   extract_instances in frozen_postprocess.py can be copied into the notebook
   after its probability blending stage. It filters components using mean
   probability and never fills gaps or uses annotations.

Important saved evidence:
- checkpoint_audit.json: metadata, hashes, hardware, original folder contents
- provenance.json: original notebook/optimization-notes hashes
- frozen_choices.json: tune decisions, written before test scores
- test_comparison.csv / test_by_size.csv / test_per_instance.csv
- paired_bootstrap_pq.csv: test delta vs original search, filename bootstrap
- paired_geometry_comparison.csv: geometry delta vs selected inference
- crop_metric_reproduction.csv: crop/full-grid validation and train-sample comparison
- annotation_disagreement.csv / interannotator_union_agreement.csv
- rasterization_audit.csv / perfect_union_cc_oracle.csv
- false_positive_annotation_attribution.csv: label-disagreement attribution only
- inference_cost.csv: stage timings; use selector_seconds + schedule_seconds +
  network_and_stitch_seconds for compute-only timing. The baseline seconds field
  also includes saving its diagnostic grid cache, which the notebook does not do.
- inference_benchmark.json / inference_batch_benchmark.csv / inference_profiler.csv
- verification.json / inference_parity.json / final_integrity.json

Probability caches use FP16 storage to bound disk use, with float32 blending and
float32 scoring after load. Model computation uses AMP. The one-frame full notebook
parity check is exact before storage; its two operating-point scores remain identical
after storage. Cache quantization at every threshold tie has not been exhaustively
validated. Do not claim small differences between inference variants are significant.

Drawings are scored independently using standard COCO polygons and strict IoU >0.5.
Grouping, merging and union-annotation oracles are diagnostic only and never used
for standard predictions or reported final PQ.
