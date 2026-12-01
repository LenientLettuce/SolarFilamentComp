# Nightmare Spell: joint expert and combined-pipeline calibration

**53-image evaluation PQ: 0.425223 → 0.429419 (+0.004197).**

The highest evaluation PQ among the compared paths is **better_ranker: 0.430959**. The calibrated combined path scores **0.429419**. The active combined configuration was chosen on calibration alone; these evaluation results do not trigger another model or threshold selection.

The balanced ridge/native router feeds the three trained experts with three-view TTA and Hann blending. The trained spatial gate and the expert candidates enter the existing five-member joint ranker. One final selection suppresses duplicates and resolves shared pixels.

## Data and fitting policy

The 106 former validation filenames were shuffled with seed 20261120, then divided into **53 calibration and 53 evaluation images**. All annotator drawings of a filename stay together. Expert thresholds, source minimum areas, bridge low thresholds, maximum gaps, bridge radii, gate component settings, final cutoff, edit margin and prior blend were selected on the calibration half only. The winner was saved and hashed before evaluation scoring began.

**This run calibrates inference parameters; it does not update neural network weights.** Existing expert, gate, verifier and ranker training is retained. The earlier combiner training used 160 fitting, 32 checkpoint-holdout and 48 calibration images, all separate from these 106 filenames.

53 former validation files used for postprocessing calibration; remaining 53 not used in this search. All 106 were observed in previous development reports, so no fresh test claim.

The organizer metric counts every prediction/GT IoU > 0.5 pair and pools counts and matched IoUs over all nonempty drawings; masks are native 2048 × 2048. All rows below are rescored on the same 53 evaluation images.

![Matched-cohort PQ](pq_summary.png)

## Evaluation comparison

| Pipeline | PQ | SQ | Pixel IoU | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| calibrated_combined | 0.429419 | 0.682821 | 0.500768 | 394 | 233 | 232 |
| inherited_combined | 0.425223 | 0.684450 | 0.495019 | 374 | 204 | 252 |
| better_ranker | 0.430959 | 0.680380 | 0.506464 | 419 | 278 | 207 |
| better_pixel_gate | 0.426311 | 0.682306 | 0.500262 | 408 | 272 | 218 |
| original_ranker | 0.411777 | 0.679330 | 0.475954 | 404 | 303 | 222 |
| base | 0.369931 | 0.669033 | 0.483006 | 410 | 447 | 216 |
| small | 0.361056 | 0.675309 | 0.463905 | 405 | 484 | 221 |
| large | 0.352577 | 0.659034 | 0.451229 | 409 | 494 | 217 |

Paired image-bootstrap 95% percentile interval for the PQ change: [-0.005453, +0.014960] (5,000 resamples). This reflects sampling variability within the development set; it does not correct for earlier exposure to these images. The interval includes zero, so this sample does not establish a reliable population improvement.

## Selected settings

| Source | Threshold | Minimum area | Bridge enabled | Low threshold | Maximum gap | Radius |
|---|---:|---:|---|---:|---:|---:|
| base | 0.3000 | 100 | True | 0.2500 | 12 | 2 |
| small | 0.4500 | 175 | True | 0.2500 | 24 | 1 |
| large | 0.3500 | 100 | False | 0.3000 | 12 | 2 |
| gate | 0.3500 | 100 | False | 0.3000 | 12 | 2 |

Final rank cutoff **0.2750**, edit margin **0.025**, prior blend **0.375**.
Bridge seed minimum area remains 100 pixels and local path-box margin remains 20 pixels. The source minimum area is applied both when proposing candidates and after overlap resolution.

The inherited expert thresholds were all 0.35, candidate minimum area was 100, and bridges used low threshold 0.30, gap 12 and radius 2. The original standalone expert report additionally applied a 475-pixel output minimum; those baseline rows retain that original policy.

## Calibration search

One coarse and one local coordinate pass across four sources; joint selector grid. Finite search, not a global optimum.

Evaluated 93 distinct complete-pipeline postprocessing configurations and 660 final selector configurations on the 53 calibration files.

| Stage | Calibration PQ |
|---|---:|
| inherited | 0.412133 |
| coarse base | 0.413289 |
| coarse small | 0.416817 |
| coarse large | 0.417039 |
| coarse gate | 0.418453 |
| refine base | 0.420049 |
| refine small | 0.420065 |
| refine large | 0.420065 |
| refine gate | 0.420065 |
| joint selector | 0.426252 |

## Cohorts must remain distinct

| Cohort | Inherited combined PQ | Calibrated combined PQ |
|---|---:|---:|
| calibration | 0.412133 | 0.426252 |
| evaluation | 0.425223 | 0.429419 |
| all_development | 0.418791 | 0.427851 |

The all-development row includes the tuning half and must not be presented as held-out performance. Neither the best displayed baseline nor the nine illustrated examples change the calibration-selected configuration.

## Evaluation by annotated native area

| Area | Calibrated PQ | Inherited PQ | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| 1-99 | 0.000000 | 0.000000 | 0 | 0 | 1 |
| 100-474 | 0.332535 | 0.315730 | 41 | 29 | 58 |
| 475-2000 | 0.447734 | 0.442392 | 244 | 152 | 97 |
| 2001-2499 | 0.448987 | 0.483912 | 26 | 12 | 17 |
| 2500+ | 0.435912 | 0.429901 | 83 | 40 | 59 |

## Reproducibility and artifacts

Run `calibrate.py`, then `report.py` from this directory using the repository Python environment. The calibration manifest records exact filenames, image seed, annotation hash, source code and checkpoint hashes. Existing expert and gate maps are reused with their original image-identity keys. Runtime parity tests reproduce inherited masks and all 98 features exactly; source minimum-area and bridge-disable tests cover the new behavior. Report generation checks every historical 106-image baseline against its prior report, the calibration objective, area-band totals and exact RLE replay for every illustrated image.

See `validation_report.json`, `per_image_scores.csv`, `size_band_scores.csv`, `paired_evaluation.csv`, `combined_predictions.json`, `selected_sources.json`, `../selection.json` and `../search_trace.json`. This run adds only compact search results and final report artifacts; it reuses native maps without duplicating them.

## Nine evaluation walkthroughs

### Highest: 20151013144654Bh.jpeg — PQ 0.679839

![Pipeline walkthrough](highest_20151013144654Bh_combined_walkthrough.png)

### Highest: 20120803102114Th.jpeg — PQ 0.647618

![Pipeline walkthrough](highest_20120803102114Th_combined_walkthrough.png)

### Highest: 20111223085314Th.jpeg — PQ 0.638007

![Pipeline walkthrough](highest_20111223085314Th_combined_walkthrough.png)

### Average: 20121129063154Uh.jpeg — PQ 0.404114

![Pipeline walkthrough](average_20121129063154Uh_combined_walkthrough.png)

### Average: 20140712195854Bh.jpeg — PQ 0.404860

![Pipeline walkthrough](average_20140712195854Bh_combined_walkthrough.png)

### Average: 20130901073614Th.jpeg — PQ 0.395754

![Pipeline walkthrough](average_20130901073614Th_combined_walkthrough.png)

### Worst: 20200116073250Uh.jpeg — PQ 0.000000

![Pipeline walkthrough](worst_20200116073250Uh_combined_walkthrough.png)

### Worst: 20200110073230Lh.jpeg — PQ 0.000000

![Pipeline walkthrough](worst_20200110073230Lh_combined_walkthrough.png)

### Worst: 20180710031950Uh.jpeg — PQ 0.000000

![Pipeline walkthrough](worst_20180710031950Uh_combined_walkthrough.png)
