"""Score one frozen round-five choice on the existing confirmation cohort."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from inference_round2.candidates import Bank
from inference_round2.evaluation import overlaps
from inference_round3.audit import CACHE as ROUND3_CACHE, band_counts, describe
from inference_round3.confirm import intervals
from inference_round3.detector_study import bank_for
from inference_round4.confirm import matched_predictions
from inference_round4.data import DIR as ROUND4
from inference_round5.geometry import DIR, areas_of, inputs
from inference_round5.predict import edit, load_locked
from inference_study.study import MODEL, ground_truth, load_coco, read, save, validation_cohorts
from pipeline.evaluate import score_drawing
from pipeline.models import load_checkpoint


def verify_counts(rles,truth,actual):
    rows = [score_drawing(drawing,rles) for drawing in truth]
    expected = [sum(row[k] for row in rows) for k in ("tp","fp","fn")]
    expected.append(sum(sum(row["ious"]) for row in rows))
    np.testing.assert_allclose(actual,expected,rtol=1e-7,atol=1e-7)


def score_frame(rles,truth):
    area = areas_of(rles)
    iou,sizes,actual = overlaps(Bank(rles,area,None,None,None,None),truth)
    counts = band_counts(iou,area,actual,sizes)
    return counts,matched_predictions(iou,area,sizes),area


def main():
    output = DIR/"confirmation.json"
    if output.exists():
        raise FileExistsError(output)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_locked(device)
    config,(_,(_,_,_,models),_),_,_ = state
    model,checkpoint = load_checkpoint(MODEL,device)
    names = validation_cohorts(checkpoint)["confirmation"]
    if names != config["confirmation"]:
        raise ValueError("Confirmation cohort differs from the lock")
    truth = ground_truth(load_coco(),names)
    prior = read(ROUND4/"confirmation_per_frame.json")
    history = read(ROUND4/"confirmation.json")
    rows = {}
    matches = np.zeros(2,int)
    preserved = 0
    for i,name in enumerate(names,1):
        info = bank_for(name,model,models["proposal"],device,"confirmation","wide")
        image,p = inputs(name,model,device,"confirmation")
        with np.load(ROUND3_CACHE/"confirmation"/Path(name).stem/"detector_view_wide.npz") as z:
            peaks,embedding = z["proposals"],z["embedding"].astype(np.float32)
        masks,base = edit(info,image,p,peaks,embedding,state)
        r4,_,base_sizes = score_frame(base,truth[name])
        np.testing.assert_allclose(r4,prior[name][2],rtol=1e-7,atol=1e-7)
        r5,precision,sizes = score_frame(masks,truth[name])
        verify_counts(masks,truth[name],r5.sum(axis=0))
        matches += precision
        guard = lambda rles,areas: Counter(rle["counts"] for rle,area in zip(rles,areas,strict=True)
                                           if area<500 or area>3000)
        before = guard(base,base_sizes)
        if guard(masks,sizes)!=before:
            raise ValueError(f"Outside-band masks changed in {name}")
        preserved += before.total()
        rows[name] = np.r_[np.asarray(prior[name]),r5[None,:,:]]
        if i==1 or i==len(names) or i%5==0:
            print(f"round-five confirmation {i}/{len(names)}",flush=True)
    labels = ("round2","round3","round4","round5")
    results = dict(zip(labels,(describe(arr) for arr in sum(rows.values()))))
    precision = dict(history["mid_precision_by_predicted_size"])
    precision["round5"] = dict(matched=int(matches[0]),total=int(matches[1]),
                               precision=float(matches[0]/max(matches[1],1)))
    candidate = results["round5"]
    checks = dict(
        pq_at_least_040=candidate["overall"]["pq"]>=.400,
        mid_recall_improved=candidate["500_3000"]["recall"]>results["round2"]["500_3000"]["recall"],
        mid_precision_improved=precision["round5"]["precision"]>precision["round2"]["precision"],
        outer_pq_within_one_point=all(candidate[b]["pq"]>=results[ref][b]["pq"]-.010
                                      for b in ("under_500","over_3000") for ref in ("round2","round4")),
    )
    ci = {label:intervals({name:row[[idx,3]] for name,row in rows.items()})
          for idx,label in enumerate(labels[:3])}
    save(DIR/"confirmation_per_frame.json",{name:row.tolist() for name,row in rows.items()})
    save(output,dict(**results,goal_checks=checks,mid_precision_by_predicted_size=precision,
                     frames=len(rows),outside_masks_preserved=preserved,paired_day_95=ci,
                     selection=config["selection"]))
    print({label:{key:row[key] for key in ("overall","500_3000","under_500","over_3000")}
           for label,row in results.items()},flush=True)
    print(checks,precision,ci["round4"]["overall"],flush=True)


if __name__ == "__main__":
    main()
