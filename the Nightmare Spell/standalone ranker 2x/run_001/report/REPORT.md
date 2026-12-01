# Nightmare Spell: doubled standalone ranker on 500 training images

**Full validation: all 106 images. PQ 0.420303 → 0.426890 (+0.006587).**

Balanced ridge/native router → three frozen UNet3+ experts with three-view TTA and Hann blending → expert-only candidate pool → five-member doubled ranker → global duplicate suppression and overlap resolution. No pixel gate or four-source combined ranker runs in this pipeline.

## Parameter count and data

**780,820 trainable ranker parameters**, exactly twice the former 390,410. Five networks have **156,164 parameters each**, 85 inputs, width 185, two residual blocks and a six-unit residual output branch with two learned scales. All parameters participate in inference; tests verify gradients through the new branch. Counts exclude the router and three segmentation networks.

**500 unique training filenames** were selected for gradient fitting, **50** other training filenames for checkpoint selection, and the remaining **51** training filenames for selector calibration. All 601 training files are assigned once; the 106 validation filenames are separate. Every annotator drawing of a filename stays in the same cohort. The ensemble was trained from scratch with AdamW, within-image pairwise ranking, and checkpoint selection by unweighted mean per-image loss. All five members use the same 500 fitting filenames with different initialization/order/dropout seeds.

Fitting files without any proposed candidates: **2**; checkpoint files without candidates: **0**. Such files have no ranker hypotheses and therefore contribute no candidate loss; their exact names are recorded in training.json.

The two candidate-empty fitting images have nonempty ground truth (one contains one 604-pixel instance; the other contains two instances totaling 526 pixels). These are misses in the upstream expert-proposal pipeline. A standalone ranker can reject or choose available candidates, but cannot recover an object when no candidate is proposed. The split was not backfilled after observing these misses.

Ranker fitting/checkpoint/calibration use only the 601 training filenames. The 106 validation images were observed in earlier reports; inherited expert postprocessing was calibrated on 53 of them. Expert checkpoints may also have used validation for stopping in earlier training. Therefore these are development validation results, not a fresh untouched test estimate.

The new ranker weights, checkpoint epochs, final cutoff and edit margin do not use validation labels. Inherited expert postprocessing is retained at the user’s request; its earlier validation exposure prevents an untouched-test interpretation.

## Frozen inference settings

| Expert | Threshold | Minimum area | Bridge | Low threshold | Gap | Radius |
|---|---:|---:|---|---:|---:|---:|
| base | 0.30 | 100 | True | 0.25 | 12 | 2 |
| small | 0.45 | 175 | True | 0.25 | 24 | 1 |
| large | 0.35 | 100 | False | 0.30 | 12 | 2 |

Final rank cutoff **0.2750**; edit margin **0.0**. Chosen on 51 training calibration files; calibration PQ **0.450258**, across 294 cutoff/margin settings. Source minimum area is also enforced after overlap resolution. Bridge seed minimum remains 100 and local path-box margin remains 20.

## All-validation results

Native 2048x2048 masks; organizer all-pairs IoU >0.5, pooled across every nonempty annotator drawing. Pixel IoU also includes empty drawings.

![Full validation PQ comparison](pq_summary.png)

| Pipeline | PQ | SQ | Pixel IoU | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| base_tuned | 0.338216 | 0.671020 | 0.491489 | 875 | 1333 | 389 |
| small_tuned | 0.333727 | 0.676307 | 0.462194 | 867 | 1383 | 397 |
| large_tuned | 0.320515 | 0.663088 | 0.468983 | 821 | 1312 | 443 |
| previous_standalone | 0.420303 | 0.680454 | 0.509617 | 807 | 542 | 457 |
| previous_ranker_tuned_experts | 0.420746 | 0.678506 | 0.507297 | 808 | 534 | 456 |
| standalone_2x | 0.426890 | 0.681569 | 0.505865 | 792 | 473 | 472 |

`previous_standalone` reproduces the former reported ranker with its original expert postprocessing. `previous_ranker_tuned_experts` uses the old ranker weights/cutoff with the newly inherited expert settings and current source-area filtering. This comparison separates changing proposals from increasing ranker capacity and fitting data. The new model also changes the ranking-pair sampling and checkpoint-loss aggregation; any difference is a whole-pipeline result, not an isolated causal estimate of doubling parameter count. The three `*_tuned` rows are the corresponding experts alone using their configured candidate area cutoff.

Paired image-bootstrap 95% interval for the new-minus-previous PQ difference: **[-0.003393, +0.016703]** (5,000 resamples). The interval includes zero; the sample does not establish a reliable population improvement. This quantifies sample variability and does not remove prior validation exposure.

## Native area breakdown

| Annotated area | New PQ | Previous PQ | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| 1-99 | 0.000000 | 0.000000 | 0 | 0 | 1 |
| 100-474 | 0.346745 | 0.331357 | 82 | 60 | 99 |
| 475-2000 | 0.428194 | 0.418302 | 478 | 333 | 220 |
| 2001-2499 | 0.449011 | 0.484058 | 52 | 23 | 34 |
| 2500+ | 0.465742 | 0.463829 | 180 | 57 | 118 |

## Training and reproducibility

Best checkpoint epochs: **[4, 6, 3, 4, 3]**. Fitting hypotheses: **47089**; checkpoint hypotheses: **4716**.

![Checkpoint loss curves](training_curves.png)

The manifest preserves exact split filenames and SHA-256 hashes of source experts, native router, source code, original annotations, data split and inherited expert settings. Each member saves its best state and resumable optimizer/RNG state. The calibration selection is frozen before validation scoring. The prior full-validation ranker PQ is independently reproduced, area counts sum to pooled counts, and nine illustrated selections are replayed with exact RLE agreement. All 106 native predictions are saved as RLE; preview images are downsampled for viewing only. Old native maps are reused in place, and fresh full-frame maps are not retained. Preparation reused 346 native map archives and streamed 361 additional frames; all 707 compact records together occupy about 25.3 MB.

Artifacts: `validation_report.json`, `predictions.json`, `selected_sources.json`, `per_image_scores.csv`, `size_band_scores.csv`, `paired_scores.csv`, `../ranker.pth`, `../selection.json`, `../manifest.json`, `../training.json`, `../preparation_records.json`, `../preparation_audit.json`, and `../empty_proposal_diagnostics.json`.

## Every validation image

The [all-106-image gallery](gallery.html) contains the input frame, the final source-colored predictions and **every annotator drawing**, with per-image PQ and counts. The [sortable CSV](per_image_scores.csv) contains metrics for all six compared paths on each validation filename.

| Filename | PQ | TP | FP | FN | Preview |
|---|---:|---:|---:|---:|---|
| 20110205082634Lh.jpeg | 0.329466 | 4 | 4 | 2 | [Open](images/20110205082634Lh.jpg) |
| 20110312082634Lh.jpeg | 0.539756 | 6 | 1 | 3 | [Open](images/20110312082634Lh.jpg) |
| 20110510063134Lh.jpeg | 0.498060 | 12 | 4 | 3 | [Open](images/20110510063134Lh.jpg) |
| 20110511063154Uh.jpeg | 0.341665 | 3 | 2 | 3 | [Open](images/20110511063154Uh.jpg) |
| 20110526122534Ch.jpeg | 0.482110 | 8 | 2 | 7 | [Open](images/20110526122534Ch.jpg) |
| 20110711071214Th.jpeg | 0.340351 | 10 | 12 | 3 | [Open](images/20110711071214Th.jpg) |
| 20110728084714Th.jpeg | 0.466976 | 2 | 0 | 1 | [Open](images/20110728084714Th.jpg) |
| 20110823120334Ch.jpeg | 0.457531 | 5 | 1 | 4 | [Open](images/20110823120334Ch.jpg) |
| 20110918112834Ch.jpeg | 0.402385 | 16 | 8 | 14 | [Open](images/20110918112834Ch.jpg) |
| 20110923112234Ch.jpeg | 0.368947 | 6 | 3 | 7 | [Open](images/20110923112234Ch.jpg) |
| 20111112193254Bh.jpeg | 0.425743 | 13 | 9 | 8 | [Open](images/20111112193254Bh.jpg) |
| 20111208063134Lh.jpeg | 0.505826 | 11 | 3 | 3 | [Open](images/20111208063134Lh.jpg) |
| 20111223085314Th.jpeg | 0.642709 | 8 | 2 | 1 | [Open](images/20111223085314Th.jpg) |
| 20120103104134Ch.jpeg | 0.488184 | 11 | 5 | 2 | [Open](images/20120103104134Ch.jpg) |
| 20120116063254Uh.jpeg | 0.505003 | 8 | 2 | 4 | [Open](images/20120116063254Uh.jpg) |
| 20120213063134Lh.jpeg | 0.448761 | 6 | 2 | 5 | [Open](images/20120213063134Lh.jpg) |
| 20120217063154Uh.jpeg | 0.523700 | 6 | 3 | 0 | [Open](images/20120217063154Uh.jpg) |
| 20120318063154Uh.jpeg | 0.396132 | 7 | 3 | 7 | [Open](images/20120318063154Uh.jpg) |
| 20120404063154Uh.jpeg | 0.281936 | 8 | 13 | 7 | [Open](images/20120404063154Uh.jpg) |
| 20120414115434Ch.jpeg | 0.642429 | 12 | 0 | 2 | [Open](images/20120414115434Ch.jpg) |
| 20120424120134Ch.jpeg | 0.456731 | 6 | 5 | 2 | [Open](images/20120424120134Ch.jpg) |
| 20120610175114Mh.jpeg | 0.443255 | 24 | 9 | 15 | [Open](images/20120610175114Mh.jpg) |
| 20120803102114Th.jpeg | 0.660705 | 24 | 4 | 1 | [Open](images/20120803102114Th.jpg) |
| 20120910074014Th.jpeg | 0.591881 | 20 | 7 | 1 | [Open](images/20120910074014Th.jpg) |
| 20120914063134Lh.jpeg | 0.467565 | 6 | 4 | 1 | [Open](images/20120914063134Lh.jpg) |
| 20121009165914Mh.jpeg | 0.117804 | 1 | 7 | 4 | [Open](images/20121009165914Mh.jpg) |
| 20121026063134Lh.jpeg | 0.357783 | 5 | 7 | 2 | [Open](images/20121026063134Lh.jpg) |
| 20121108155954Bh.jpeg | 0.272019 | 2 | 4 | 4 | [Open](images/20121108155954Bh.jpg) |
| 20121118092514Th.jpeg | 0.437956 | 10 | 5 | 7 | [Open](images/20121118092514Th.jpg) |
| 20121129063154Uh.jpeg | 0.340478 | 7 | 5 | 6 | [Open](images/20121129063154Uh.jpg) |
| 20121218063534Lh.jpeg | 0.287780 | 10 | 11 | 14 | [Open](images/20121218063534Lh.jpg) |
| 20130303063134Lh.jpeg | 0.401094 | 2 | 0 | 3 | [Open](images/20130303063134Lh.jpg) |
| 20130405114734Ch.jpeg | 0.459406 | 7 | 1 | 6 | [Open](images/20130405114734Ch.jpg) |
| 20130616070414Th.jpeg | 0.461849 | 6 | 2 | 3 | [Open](images/20130616070414Th.jpg) |
| 20130705161714Mh.jpeg | 0.438629 | 7 | 4 | 3 | [Open](images/20130705161714Mh.jpg) |
| 20130716162214Mh.jpeg | 0.259123 | 6 | 11 | 8 | [Open](images/20130716162214Mh.jpg) |
| 20130719140154Bh.jpeg | 0.294330 | 14 | 19 | 16 | [Open](images/20130719140154Bh.jpg) |
| 20130808140054Bh.jpeg | 0.250539 | 3 | 4 | 6 | [Open](images/20130808140054Bh.jpg) |
| 20130809072814Th.jpeg | 0.391098 | 6 | 7 | 2 | [Open](images/20130809072814Th.jpg) |
| 20130901073614Th.jpeg | 0.457706 | 10 | 7 | 3 | [Open](images/20130901073614Th.jpg) |
| 20130921060834Lh.jpeg | 0.289356 | 4 | 2 | 7 | [Open](images/20130921060834Lh.jpg) |
| 20130923060834Lh.jpeg | 0.481192 | 10 | 4 | 4 | [Open](images/20130923060834Lh.jpg) |
| 20130925143254Bh.jpeg | 0.433249 | 19 | 8 | 15 | [Open](images/20130925143254Bh.jpg) |
| 20131019080114Th.jpeg | 0.322607 | 3 | 4 | 2 | [Open](images/20131019080114Th.jpg) |
| 20131107043054Uh.jpeg | 0.309959 | 15 | 24 | 12 | [Open](images/20131107043054Uh.jpg) |
| 20131224192154Bh.jpeg | 0.476402 | 8 | 2 | 3 | [Open](images/20131224192154Bh.jpg) |
| 20131229112414Th.jpeg | 0.549547 | 20 | 4 | 7 | [Open](images/20131229112414Th.jpg) |
| 20140409081614Th.jpeg | 0.495155 | 4 | 3 | 0 | [Open](images/20140409081614Th.jpg) |
| 20140411013854Uh.jpeg | 0.532678 | 5 | 1 | 2 | [Open](images/20140411013854Uh.jpg) |
| 20140414195834Ch.jpeg | 0.190055 | 11 | 31 | 21 | [Open](images/20140414195834Ch.jpg) |
| 20140607112354Uh.jpeg | 0.571892 | 6 | 1 | 1 | [Open](images/20140607112354Uh.jpg) |
| 20140609195854Bh.jpeg | 0.408051 | 7 | 8 | 5 | [Open](images/20140609195854Bh.jpg) |
| 20140712195854Bh.jpeg | 0.375984 | 5 | 4 | 4 | [Open](images/20140712195854Bh.jpg) |
| 20140803234534Lh.jpeg | 0.409637 | 6 | 5 | 3 | [Open](images/20140803234534Lh.jpg) |
| 20140921195854Bh.jpeg | 0.542285 | 9 | 4 | 2 | [Open](images/20140921195854Bh.jpg) |
| 20141214201834Ch.jpeg | 0.450360 | 22 | 8 | 11 | [Open](images/20141214201834Ch.jpg) |
| 20150112081954Uh.jpeg | 0.420975 | 19 | 11 | 12 | [Open](images/20150112081954Uh.jpg) |
| 20150228082414Th.jpeg | 0.396864 | 19 | 20 | 9 | [Open](images/20150228082414Th.jpg) |
| 20150314081954Uh.jpeg | 0.321873 | 6 | 6 | 5 | [Open](images/20150314081954Uh.jpg) |
| 20150315082034Lh.jpeg | 0.430925 | 7 | 3 | 4 | [Open](images/20150315082034Lh.jpg) |
| 20150421140454Bh.jpeg | 0.498173 | 35 | 16 | 12 | [Open](images/20150421140454Bh.jpg) |
| 20150617161314Mh.jpeg | 0.509793 | 12 | 6 | 2 | [Open](images/20150617161314Mh.jpg) |
| 20150621161314Mh.jpeg | 0.436933 | 8 | 2 | 7 | [Open](images/20150621161314Mh.jpg) |
| 20150626161514Mh.jpeg | 0.346185 | 4 | 2 | 5 | [Open](images/20150626161514Mh.jpg) |
| 20150630083214Th.jpeg | 0.504365 | 4 | 1 | 3 | [Open](images/20150630083214Th.jpg) |
| 20150806082034Lh.jpeg | 0.410188 | 15 | 13 | 6 | [Open](images/20150806082034Lh.jpg) |
| 20151013144654Bh.jpeg | 0.740189 | 8 | 0 | 1 | [Open](images/20151013144654Bh.jpg) |
| 20151105133734Ch.jpeg | 0.400975 | 3 | 1 | 2 | [Open](images/20151105133734Ch.jpg) |
| 20151118172314Mh.jpeg | 0.504177 | 6 | 3 | 1 | [Open](images/20151118172314Mh.jpg) |
| 20151119133734Ch.jpeg | 0.362561 | 11 | 13 | 6 | [Open](images/20151119133734Ch.jpg) |
| 20151128133714Th.jpeg | 0.596257 | 2 | 0 | 1 | [Open](images/20151128133714Th.jpg) |
| 20151219133734Ch.jpeg | 0.498082 | 8 | 2 | 4 | [Open](images/20151219133734Ch.jpg) |
| 20151224133734Ch.jpeg | 0.378885 | 6 | 5 | 6 | [Open](images/20151224133734Ch.jpg) |
| 20160103133734Ch.jpeg | 0.450347 | 5 | 1 | 5 | [Open](images/20160103133734Ch.jpg) |
| 20160125154854Bh.jpeg | 0.298226 | 4 | 4 | 3 | [Open](images/20160125154854Bh.jpg) |
| 20160127225034Lh.jpeg | 0.355546 | 6 | 4 | 8 | [Open](images/20160127225034Lh.jpg) |
| 20160315133714Th.jpeg | 0.604728 | 7 | 1 | 1 | [Open](images/20160315133714Th.jpg) |
| 20160703133714Th.jpeg | 0.607528 | 17 | 1 | 5 | [Open](images/20160703133714Th.jpg) |
| 20160925165814Mh.jpeg | 0.532194 | 7 | 1 | 4 | [Open](images/20160925165814Mh.jpg) |
| 20161129022454Uh.jpeg | 0.458911 | 12 | 4 | 8 | [Open](images/20161129022454Uh.jpg) |
| 20161205133714Th.jpeg | 0.358758 | 5 | 4 | 4 | [Open](images/20161205133714Th.jpg) |
| 20161217133734Ch.jpeg | 0.332731 | 1 | 0 | 2 | [Open](images/20161217133734Ch.jpg) |
| 20161222133714Th.jpeg | 0.271339 | 3 | 3 | 6 | [Open](images/20161222133714Th.jpg) |
| 20161229133734Ch.jpeg | 0.518831 | 6 | 1 | 2 | [Open](images/20161229133734Ch.jpg) |
| 20170218173710Mh.jpeg | 0.112188 | 2 | 8 | 9 | [Open](images/20170218173710Mh.jpg) |
| 20170310133730Ch.jpeg | 0.000000 | 0 | 3 | 3 | [Open](images/20170310133730Ch.jpg) |
| 20170408133710Th.jpeg | 0.000000 | 0 | 1 | 2 | [Open](images/20170408133710Th.jpg) |
| 20170502233130Lh.jpeg | 0.672879 | 3 | 0 | 1 | [Open](images/20170502233130Lh.jpg) |
| 20170609133710Th.jpeg | 0.642749 | 3 | 0 | 1 | [Open](images/20170609133710Th.jpg) |
| 20170702133730Ch.jpeg | 0.156923 | 1 | 3 | 2 | [Open](images/20170702133730Ch.jpg) |
| 20170719235330Lh.jpeg | 0.404099 | 3 | 2 | 2 | [Open](images/20170719235330Lh.jpg) |
| 20171106171510Mh.jpeg | 0.595473 | 6 | 0 | 2 | [Open](images/20171106171510Mh.jpg) |
| 20180202130330Ch.jpeg | 0.340406 | 3 | 3 | 3 | [Open](images/20180202130330Ch.jpg) |
| 20180309000910Mh.jpeg | 0.000000 | 0 | 0 | 2 | [Open](images/20180309000910Mh.jpg) |
| 20180710031950Uh.jpeg | 0.000000 | 0 | 0 | 1 | [Open](images/20180710031950Uh.jpg) |
| 20180801232450Bh.jpeg | 0.000000 | 0 | 0 | 1 | [Open](images/20180801232450Bh.jpg) |
| 20180804234530Lh.jpeg | 0.760147 | 3 | 0 | 0 | [Open](images/20180804234530Lh.jpg) |
| 20200110073230Lh.jpeg | 0.000000 | 0 | 0 | 3 | [Open](images/20200110073230Lh.jpg) |
| 20200114073230Lh.jpeg | 0.351149 | 2 | 2 | 1 | [Open](images/20200114073230Lh.jpg) |
| 20200116073250Uh.jpeg | 0.000000 | 0 | 0 | 1 | [Open](images/20200116073250Uh.jpg) |
| 20201227202710Mh.jpeg | 0.499896 | 8 | 1 | 4 | [Open](images/20201227202710Mh.jpg) |
| 20210621133650Bh.jpeg | 0.513243 | 1 | 0 | 1 | [Open](images/20210621133650Bh.jpg) |
| 20210812044930Lh.jpeg | 0.409292 | 1 | 0 | 2 | [Open](images/20210812044930Lh.jpg) |
| 20211119103130Ch.jpeg | 0.514095 | 4 | 1 | 1 | [Open](images/20211119103130Ch.jpg) |
| 20211231223430Lh.jpeg | 0.447429 | 6 | 6 | 0 | [Open](images/20211231223430Lh.jpg) |
| 20220718185352Mh.jpeg | 0.500438 | 8 | 0 | 4 | [Open](images/20220718185352Mh.jpg) |

## Nine detailed walkthroughs

### Highest: 20180804234530Lh.jpeg — PQ 0.760147

![Ranker walkthrough](highest_20180804234530Lh_walkthrough.png)

### Highest: 20151013144654Bh.jpeg — PQ 0.740189

![Ranker walkthrough](highest_20151013144654Bh_walkthrough.png)

### Highest: 20170502233130Lh.jpeg — PQ 0.672879

![Ranker walkthrough](highest_20170502233130Lh_walkthrough.png)

### Average: 20140609195854Bh.jpeg — PQ 0.408051

![Ranker walkthrough](average_20140609195854Bh_walkthrough.png)

### Average: 20210812044930Lh.jpeg — PQ 0.409292

![Ranker walkthrough](average_20210812044930Lh_walkthrough.png)

### Average: 20140803234534Lh.jpeg — PQ 0.409637

![Ranker walkthrough](average_20140803234534Lh_walkthrough.png)

### Worst: 20200116073250Uh.jpeg — PQ 0.000000

![Ranker walkthrough](worst_20200116073250Uh_walkthrough.png)

### Worst: 20200110073230Lh.jpeg — PQ 0.000000

![Ranker walkthrough](worst_20200110073230Lh_walkthrough.png)

### Worst: 20180801232450Bh.jpeg — PQ 0.000000

![Ranker walkthrough](worst_20180801232450Bh_walkthrough.png)
