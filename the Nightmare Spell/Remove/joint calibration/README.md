# Joint calibration of the Nightmare Spell pipeline

Uses the frozen trained experts, balanced ridge/native router, learned pixel gate,
standalone ranker/verifier priors, and five-member four-source joint ranker.
Expert/gate postprocessing and final selector settings are chosen on 53 of the
106 original validation filenames; the other 53 are excluded from this search.
All 106 were observed in previous reports, so these remain development results.
This calibrates inference parameters without updating network weights.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -u 'the Nightmare Spell/joint calibration/calibrate.py' --workers 3
.\.venv\Scripts\python.exe -u 'the Nightmare Spell/joint calibration/report.py'
.\.venv\Scripts\python.exe -m pytest 'the Nightmare Spell/joint calibration/test_runtime.py' -q
.\.venv\Scripts\python.exe 'the Nightmare Spell/joint calibration/inference.py' --image 'path/to/image.jpeg' --output predictions.json
```

`run_002/manifest.json` records exact split filenames and dependency hashes.
`selection.json` is saved before evaluating the remaining 53 images. The coarse
and local coordinate passes optimize whole-pipeline pooled organizer PQ, then
jointly search final cutoff, edit margin and prior blend. This finite search is
not evidence of a global optimum. Full stage traces and search results are
retained, and resumed runs require the same input hashes.

The source area minimum applies both to candidates and to final masks after
overlap resolution. Bridge seed minimum and path-box margin remain inherited.
All 98 joint-ranker features retain their original definitions. Cached mask
geometry is reused, while agreement/support features are recomputed whenever
the source pools change. Tests check exact inherited parity and feature parity
after changing settings.

The final report is `run_002/report/REPORT.md`, with `gallery.html`, CSV metrics,
RLE predictions and JSON provenance. Comparisons are rescored on identical
cohorts; the full 106-image development result is separated from the 53-image
evaluation result. Native expert/gate maps are reused, not copied.

`run_001` retains only the initial inherited baseline evaluation from before a
feature-cache performance improvement; it has no selected model or report.
