"""Paired confirmation for the locked fourth-round contour selector."""

import cv2
import numpy as np
from pycocotools import mask as coco
import torch

from inference_round2.candidates import Bank
from inference_round2.evaluation import overlaps
from inference_round3.audit import BANDS, band_counts, describe
from inference_round3.confirm import intervals
from inference_round3.detector_study import bank_for
from inference_round3.lock import DIR as PREVIOUS
from inference_round4.data import DIR
from inference_round4.predict import load_locked, predictions
from inference_study.study import MODEL, TRAIN_IMAGES, ground_truth, load_coco, load_gray, read, save, validation_cohorts
from pipeline.evaluate import score_drawing
from pipeline.models import load_checkpoint


def matched_predictions(iou, areas, sizes):
    mid = (areas>=500) & (areas<=3000)
    hit = iou[mid]>.5
    matched = sum(part.any(axis=1).sum() for part in np.split(hit,sizes.cumsum()[:-1],axis=1))
    return np.array([matched,int(mid.sum())*len(sizes)],int)


def main():
    output = DIR/"confirmation.json"
    if output.exists():
        raise FileExistsError(output)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_locked(device)
    config, (_,_,_,models), _ = state
    model, checkpoint = load_checkpoint(MODEL,device)
    names = validation_cohorts(checkpoint)["confirmation"]
    if names != config["confirmation"]:
        raise ValueError("Confirmation cohort differs from the lock")
    truth = ground_truth(load_coco(),names)
    history = read(PREVIOUS/"confirmation_per_frame.json")
    files = {}
    prediction_size_precision = np.zeros((3,2),int)
    protected_count = 0
    for i,name in enumerate(names,1):
        info = bank_for(name,model,models["proposal"],device,"confirmation","wide")
        rles, r2, r3 = predictions(info,load_gray(TRAIN_IMAGES/name),state)
        base = info.bank
        old_iou, sizes, actual = overlaps(base,truth[name])
        history_rows = np.stack([band_counts(old_iou[k],base.areas[k],actual,sizes) for k in (r2,r3)])
        np.testing.assert_allclose(history_rows,history[name],rtol=1e-7,atol=1e-7)
        areas = np.array([int(coco.area(rle)) for rle in rles],int)
        iou, verified_sizes, verified_areas = overlaps(Bank(rles,areas,None,None,None,None),truth[name])
        np.testing.assert_array_equal(verified_sizes,sizes)
        np.testing.assert_array_equal(verified_areas,actual)
        candidate = band_counts(iou,areas,actual,sizes)
        if i in (1,len(names)):
            independent = [score_drawing(drawing,rles) for drawing in truth[name]]
            expected = [sum(s[key] for s in independent) for key in ("tp","fp","fn")]
            expected.append(sum(sum(s["ious"]) for s in independent))
            np.testing.assert_allclose(candidate.sum(axis=0),expected,rtol=1e-7,atol=1e-7)
        files[name] = np.concatenate((history_rows,candidate[None]))
        for row,k in zip(prediction_size_precision[:2],(r2,r3)):
            row += matched_predictions(old_iou[k],base.areas[k],sizes)
        prediction_size_precision[2] += matched_predictions(iou,areas,sizes)
        before = {rle["counts"] for rle,area,used in zip(base.rles,base.areas,r3,strict=True)
                  if used and (area<500 or area>3000)}
        after = {rle["counts"] for rle,area in zip(rles,areas,strict=True) if area<500 or area>3000}
        if before != after:
            raise ValueError(f"Outside-band predictions changed on {name}")
        protected_count += len(before)
        if i==1 or i==len(names) or i%5==0:
            print(f"round-four confirmation {i}/{len(names)}",flush=True)
    labels = ("round2","round3","round4")
    results = dict(zip(labels,(describe(row) for row in sum(files.values()))))
    precision = {name:dict(matched=int(row[0]),total=int(row[1]),precision=float(row[0]/max(row[1],1)))
                 for name,row in zip(labels,prediction_size_precision)}
    base, previous, current = [results[name] for name in labels]
    checks = dict(pq_at_least_040=current["overall"]["pq"]>=.400,
                  mid_recall_improved=current["500_3000"]["recall"]>base["500_3000"]["recall"],
                  mid_precision_improved=precision["round4"]["precision"]>precision["round2"]["precision"],
                  outer_pq_within_one_point=all(current[band]["pq"]>=reference[band]["pq"]-.010
                                               for band in ("under_500","over_3000")
                                               for reference in (base,previous)))
    paired = {label:intervals({name:row[[index,2]] for name,row in files.items()})
              for index,label in enumerate(labels[:2])}
    output_data = dict(**results,goal_checks=checks,mid_precision_by_predicted_size=precision,
                       outside_masks_preserved=protected_count,paired_day_95=paired,
                       frames=len(names),bands=BANDS,selection=config["selection"])
    save(DIR/"confirmation_per_frame.json",{name:row.tolist() for name,row in files.items()})
    save(output,output_data)
    print({key:{k:row[k] for k in ("overall","500_3000","under_500","over_3000")}
           for key,row in results.items()},flush=True)
    print(checks,precision,paired["round3"]["overall"],flush=True)


if __name__ == "__main__":
    main()
