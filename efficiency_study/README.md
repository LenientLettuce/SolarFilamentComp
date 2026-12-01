# Local model efficiency study

Start with `REPORT.md` for findings, `MEASUREMENTS.md` for all measured tables,
`results/compiled_comparison.png` and `results/efficiency_comparison.png` for
speed/memory charts, and `results/learning_check.png` for exploratory learning
curves. `results/audit.json` records the completed-run/constraint checks.

All study code, newly built data, experimental weights, logs, and results live
here. Production pipeline code and existing checkpoints/caches are not edited.
Use the repository's `.venv/Scripts/python.exe`; system Python has no PyTorch.

Constraints: BASE and CAT at most 20; five encoder levels still derive deeper
widths up to 320. Start with 10% of each existing file-disjoint split, seed 42,
rounded up by the production fraction function (61 train + 11 validation files).
No validation file is used for training. Existing training-only ratio2 policy,
dense training crops and original validation annotations are retained.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe efficiency_study/prepare_data.py
.\.venv\Scripts\python.exe efficiency_study/run_benchmarks.py
.\.venv\Scripts\python.exe efficiency_study/benchmark.py --variant reference20 --layout nchw --profile
.\.venv\Scripts\python.exe efficiency_study/run_followup.py compiled reference20 narrow20_12 project_first20 combined20_12
.\.venv\Scripts\python.exe efficiency_study/run_followup.py learn reference20 narrow20_12 project_first20 combined20_12
.\.venv\Scripts\python.exe efficiency_study/run_followup.py frames reference20 narrow20_12 project_first20 combined20_12
.\.venv\Scripts\python.exe efficiency_study/check_native_bn.py
.\.venv\Scripts\python.exe efficiency_study/benchmark.py --variant native_bn20 --profile
.\.venv\Scripts\python.exe efficiency_study/summarize.py
.\.venv\Scripts\python.exe efficiency_study/audit_results.py
```

`prepare_data.py` always creates a timestamped new cache and verifies zero reused
sources, SQLite integrity and exact selected-file membership. It updates
`data_manifest.json`; later stages consume only that cache. Save/copy a manifest
before rerunning preparation if you need to retain the previous run identity.

Microbenchmarks use real cached tiles resident on the GPU, batch 2, FP16 AMP,
channels-last, fused Adam, 8 warmup steps and 3 blocks of 15 timed training steps.
Timing uses wall time with CUDA synchronization only around blocks. Forward
Conv2d MACs are counted analytically with output-shape hooks, per tile, including
auxiliary heads in training; BN, interpolation and other operations are excluded
from that arithmetic count. Each variant runs in a fresh subprocess. CUDA/cuDNN
and compiler caches may persist across processes; compilation/setup measurements
are not guaranteed cold-cache measurements. Profiling runs separately after
timing and includes 3 eager training steps, even for architecture variants.

Learning probes use all 1,790 positive training tiles and all 209 positive
validation tiles in this fraction, 3 epochs, batch 8, learning rate 1e-4, seed 42,
augmentation seed 123, identical shuffle order, ordinary eager training.
Learning and full-frame checks disable cuDNN algorithm search to avoid its
per-shape startup cost in these short runs; the speed benchmarks enable it.
All parameters must receive finite gradients before a benchmark is accepted. The
projection-first variant starts with exactly the reference model weights; other
shape changes require different decoder tensors, while the encoder initialization
is shared. These are short learning checks, not converged quality comparisons.

Full-frame evaluation uses all 11 selected validation files, seeded crops,
three-view TTA, stride 256, Hann blending, threshold 0.5, no area filtering or
closing, and original annotations scored per drawing. It includes unselected
pixels and false positives, unlike positive-tile validation. Postprocessing is
fixed and not tuned on this subset. No result is an estimate for a BASE/CAT-40
model or a Kaggle GPU.
