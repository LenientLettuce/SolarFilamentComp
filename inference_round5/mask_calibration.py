"""Cross-fit mask confidence from independent source scores and shape evidence."""

from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn

from inference_round2.tune import split_folds
from inference_round3.audit import CACHE as ROUND3_CACHE, band_counts, describe
from inference_round4.appearance import predict as appearance_score
from inference_round4.data import CACHE as ROUND4_CACHE, acceptable, development
from inference_round4.patches import target_scores
from inference_round4.predict import load_locked
from inference_round5.agreement import features, load_models, predict
from inference_round5.boundaries import cached, reference_for
from inference_round5.center_study import assign_peak, shape_choices
from inference_round5.geometry import CACHE
from inference_study.study import save


class MaskCalibrator(nn.Module):
    def __init__(self, columns):
        super().__init__()
        self.register_buffer("center",torch.zeros(columns))
        self.register_buffer("scale",torch.ones(columns))
        self.network = nn.Sequential(nn.Linear(columns,32),nn.SiLU(),nn.Dropout(.15),
                                     nn.Linear(32,24),nn.SiLU(),nn.Dropout(.10),nn.Linear(24,3))

    def forward(self,x):
        return self.network(((x-self.center)/self.scale).clamp(-6,6)).sigmoid()


def mask_features(frame, agreement, patch):
    # Use direct measurements and models fitted only on original checkpoint training images.
    columns = (0,3,4,6,11,19,20,21,25,26,28,31,34,38,41,52,55,58,61,64,67,
               80,81,82,83,85,86,88,89,90,91)
    return np.column_stack((frame.features[:,columns],frame.features[:,-16:],
                            agreement,patch)).astype(np.float32)


def examples(frames, x):
    inputs,labels,weight = [],[],[]
    for frame,v in zip(frames,x,strict=True):
        use = (frame.areas>=500)&(frame.areas<=3000)
        y = target_scores(frame.iou[use],frame.drawing_sizes)
        overlap = frame.containment[np.ix_(use,use)]
        # Keep strong lookalikes represented without allowing dozens of variants to dominate.
        density = np.maximum((overlap>=.75).sum(axis=1),1)
        sample = (.45+frame.features[use,81])/np.sqrt(density)
        inputs.append(v[use])
        labels.append(y)
        weight.append(sample)
    return tuple(np.concatenate(values) for values in (inputs,labels,weight))


def train(frames,x,seed,device):
    torch.manual_seed(seed)
    x,y,w = [torch.from_numpy(v).to(device,dtype=torch.float32) for v in examples(frames,x)]
    model = MaskCalibrator(x.shape[1]).to(device)
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp(min=.006))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0016,weight_decay=.08)
    weights = y.new_tensor([1.,.45,.60])
    for _ in range(56):
        for ids in torch.randperm(len(x),device=device).split(384):
            estimated = model(x[ids])
            loss = (((estimated-y[ids]).square()*weights).mean(dim=1)*w[ids]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def score(model,x,device):
    return model(torch.from_numpy(x).to(device)).cpu().numpy()


def evidence(frames,device):
    agree = load_models(device)
    _,_,appearance = load_locked(device)
    out = []
    for frame in frames:
        name = Path(frame.name).stem
        with np.load(ROUND3_CACHE/"tune"/name/"detector_view_wide.npz") as cache:
            peaks = cache["proposals"]
            x = features(peaks,cache["embedding"].astype(np.float32))
        probability = np.mean([predict(model,x) for model in agree],axis=0)
        ids,confidence,inside = assign_peak(peaks,frame.features,probability)
        patch_path = ROUND4_CACHE/"patch_tune"/(name+".npz")
        patch = np.zeros((len(frame.areas),3),np.float32)
        if patch_path.exists():
            with np.load(patch_path) as data:
                patch[data["indexes"]] = appearance_score(appearance,data["patches"],data["geometry"])
        out.append((mask_features(frame,confidence,patch),ids,confidence,inside))
    return out


def crossfit(frames,x,device):
    out = [None]*len(frames)
    for i,fold in enumerate(split_folds(frames)):
        training = [j for j,f in enumerate(frames) if f.name[:8] not in fold]
        model = train([frames[j] for j in training],[x[j] for j in training],9121+i,device)
        for j,f in enumerate(frames):
            if f.name[:8] in fold:
                out[j] = score(model,x[j],device)
        print(f"mask calibration fold {i+1}/5",flush=True)
    return out


class Selection:
    def __init__(self, frame, choice, predicted, ids, inside):
        self.frame = frame
        self.areas,self.iou,self.owners,self.conflicts = choice
        self.quality = predicted
        self.ids = ids
        self.editable = (self.areas>=550)&(self.areas<=3000)
        self.eligible = (frame.areas>=500)&(frame.areas<=3000)&inside
        self.eligible[self.owners] = False

    def apply(self,rule):
        threshold = rule["drop"] + .04*(self.areas<1000)
        quality = self.quality[self.owners]
        keep = ~(self.editable & (quality<threshold) & (self.frame.features[self.owners,81]<rule["drop_d"]))
        available = self.eligible & (self.quality>=rule["add"])
        order = np.flatnonzero(available)
        order = order[np.argsort(-self.quality[order],kind="stable")]
        claimed = set(self.ids[self.owners[keep]])-{-1}
        blocked = self.conflicts[:,keep].any(axis=1)
        selected = []
        for ident in order:
            if not blocked[ident] and self.ids[ident] not in claimed:
                selected.append(ident)
                claimed.add(self.ids[ident])
                blocked |= self.frame.containment[ident]>=.42
        return keep,np.asarray(selected,int)

    def counts(self,rule):
        keep,add = self.apply(rule)
        return band_counts(np.r_[self.iou[keep],self.frame.iou[add]],
                           np.r_[self.areas[keep],self.frame.areas[add]],
                           self.frame.truth_areas,self.frame.drawing_sizes)


def main():
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames,prior,_,_ = development()
    base = cached(frames)
    baseline = reference_for(frames,base)
    x = evidence(frames,device)
    path = CACHE/"mask_calibration_oof.npz"
    if path.exists():
        with np.load(path) as saved:
            out = [saved[f"q{i}"] for i in range(len(frames))]
    else:
        out = crossfit(frames,[a[0] for a in x],device)
        np.savez_compressed(path,**{f"q{i}":p for i,p in enumerate(out)})
    rows = []
    choices = shape_choices(frames,base,None)
    for weight in (.40,.68,1.):
        mixed = [(1-weight)*p[:,0]+weight*q[:,0] for p,q in zip(prior,out)]
        editors = [Selection(f,c,q,a[1],a[3]) for f,c,q,a in zip(frames,choices,mixed,x)]
        for drop,drop_d,add in product((0.,.12,.18,.24,.30),(.25,.35,.45,1.),(.20,.26,.32,.40,1.1)):
            rule = dict(drop=drop,drop_d=drop_d,add=add)
            stats = describe(sum(editor.counts(rule) for editor in editors))
            rows.append(dict(weight=weight,rule=rule,**stats))
    rows.sort(key=lambda r:r["overall"]["pq"],reverse=True)
    save(CACHE/"mask_calibration_development.json",dict(reference=baseline,rows=rows))
    best = next((r for r in rows if acceptable(r,baseline)),None)
    for label,row in (("best",rows[0]),("qualifying",best)):
        print(label,None if row is None else (row["weight"],row["rule"],row["overall"],row["500_3000"]),flush=True)


if __name__ == "__main__":
    main()
