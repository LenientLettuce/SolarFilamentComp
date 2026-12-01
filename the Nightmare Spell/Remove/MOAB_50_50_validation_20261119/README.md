# Nightmare Spell: 50/50 experts with MOAB helper models

This isolated run uses the newer Nightmare Spell UNet3+ checkpoints (50 base
channels, 50 skip projection channels, four levels) and the three existing MOAB
helper models, copied unchanged from `MOAB/runs/local-001`:

- `router.pth`: selects 256 × 256 native-resolution crops on a 192-pixel grid.
- `gate.pth`: predicts pixelwise weights for the three expert probabilities.
- `filament_selector.pth`: ranks whole-filament candidates, optionally extending
  or trimming them with another expert.

`base/best_model.pth`, `small/best_model.pth`, and `large/best_model.pth` are exact
copies of the repaired checkpoints in `the Nightmare Spell/Trained Models`.
The full source paths, SHA-256 hashes, architecture, and epochs are in `run.json`.
Neither experts nor helper models are retrained in this run.

Each selected crop uses three-view probability averaging: original, horizontal
flip, and vertical flip. A Hann window blends overlapping crops. The gate receives
the averaged expert probabilities converted back to logits. Its probabilities
are also blended with the Hann window. The filament selector operates on the
three experts' independently blended full-frame maps, matching MOAB's code.
The pixel gate and filament selector are evaluated as alternative mixtures.

All 106 original validation files are evaluated against every nonempty annotator
drawing using the organizer's all-pairs IoU > 0.5 PQ metric. Validation is
file-disjoint from training for all six checkpoints. The 12 calibration files
select between four frozen selector configurations. These calibration files
were excluded from MOAB's original expert training but were included in the
newer experts' 601-file training split; they are training calibration here.

The router is retained, so "full validation" means every validation frame with
MOAB's selected tiles, rather than forcing every background tile through the
experts. The segmentation threshold remains 0.35; ordinary member/gate instance
filtering uses 475 pixels. The selector's candidate minimum remains 100 pixels.

Resume or reproduce from the repository root:

```powershell
.\.venv\Scripts\python.exe -u -m MOAB.evaluate_transferred --moab-run MOAB/runs/local-001 --trained-models 'the Nightmare Spell/Trained Models' --output-dir 'the Nightmare Spell/MOAB_50_50_validation_20261119'
```

Completed frame candidates and gate masks are cached atomically. Cache identity
includes checkpoint/code hashes and each input image's path, size, and timestamp.
`progress.json` records completed frames and `run.log` records execution progress.
The finished report, all image scores, size-band metrics, nine full inference
walkthroughs, final-resolution overlays, and an HTML gallery are under `report`.
