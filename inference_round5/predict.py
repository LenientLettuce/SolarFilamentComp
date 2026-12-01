"""Run the frozen segmenter with the locked fifth-round mask selector."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco
import torch
from tqdm.auto import tqdm

from inference_round2.views import centered_crops, centered_view, quantize_view
from inference_round3.candidates import blend_supported, build_mid_bank
from inference_round3.detector_study import detector_view
from inference_round3.evaluation import Frame
from inference_round3.predict import candidate_quality, select_masks, validate_hash
from inference_round3.views import compute_views
from inference_round4.lock import PRESET as ROUND4
from inference_round4.predict import load_locked as load_round4
from inference_round5.agreement import features, load_models, predict
from inference_round5.center_study import Editor, assign_peak
from inference_round5.combine import rank_replacements, replace
from inference_round5.fragments import fragment_bank
from inference_round5.frame_prior import canonical, frame_features
from inference_round5.geometry import areas_of, containment, round4_masks
from inference_round5.lock import PRESET
from inference_round5.relative import RelativeContour
from inference_round5.relative_study import pair_bank
from inference_study.study import MODEL, inference, read
from pipeline.data import TEST_IMAGES, list_images, load_gray
from pipeline.models import load_checkpoint
from pipeline.submission import mask_to_counts, validate_submission, write_submission


def load_locked(device, checkpoint=MODEL, path=PRESET):
    config = read(path)
    validate_hash(checkpoint,config["checkpoint_sha256"])
    validate_hash(ROUND4,config["round4_sha256"])
    artifacts = config["artifacts"]
    center = []
    if "center" in artifacts:
        a = artifacts["center"]
        center = load_models(device,validate_hash(path.with_name(a["file"]),a["sha256"]))
    pair = None
    if "shape" in artifacts:
        a = artifacts["shape"]
        pair = RelativeContour().to(device)
        pair.load_state_dict(torch.load(validate_hash(path.with_name(a["file"]),a["sha256"]),
                                        map_location=device,weights_only=True))
        pair.eval()
    return config,load_round4(device,checkpoint),center,pair


def prediction_inputs(model,image,device,state):
    _,(_,round3,_),_,_ = state
    _,_,_,models = round3
    native,coords,_ = inference(model,image,device,"baseline")
    centered,weight = quantize_view(*centered_view(model,image,device,centered_crops(image,native,coords)))
    wide,contrast = (p.astype(np.float16).astype(np.float32)
                     for p in compute_views(model,image,device,native,centered,weight))
    detected = detector_view(models["proposal"],model,image,device,adaptive=True,native=native)
    bank = build_mid_bank(image,native,centered,weight,wide,contrast,detection=detected,adaptive_detector=True)
    peaks,prob,embedding = detected
    return bank,blend_supported(native,wide,contrast,prob),peaks,embedding


def edit(info,image,probability,peaks,embedding,state):
    config,round4,models,shape_model = state
    _,round3,_ = round4
    preset,_,_,model_bank = round3
    q = candidate_quality(info,preset,model_bank)
    _,current = select_masks(info,*round3,quality=q)
    base,owners = round4_masks(info,image,current,q,round4)
    bank = info.bank
    areas = areas_of(base)
    choice = config["selection"]
    keep = np.ones(len(base),bool)
    rescue = np.empty(0,int)
    if choice["center"]:
        x = features(peaks,embedding)
        probabilities = np.mean([predict(model,x) for model in models],axis=0)
        assigned = assign_peak(peaks,info.features,probabilities)
        frame = Frame("",bank.areas,info.features,info.original,info.containment,
                      info.sources,None,None,None)
        clash = containment(bank.rles,base,bank.areas,areas)>=.42
        editor = Editor(frame,(areas,None,owners,clash),q,*assigned)
        rule = choice["center_config"]["rule"]
        if config["calibration"] is not None:
            p = config["calibration"]
            x = frame_features(frame,peaks,canonical(frame))
            offset = ((x-p["mean"])/p["scale"]).clip(-4,4)@p["coefficients"]
            bias = np.clip(choice["center_config"]["factor"]*offset,-.15,.15)
            rule = {**rule,"add":rule["add"]-bias,"drop":rule["drop"]-bias}
        keep,rescue = editor.select(rule)
    alternate = []
    if choice["shape"]:
        method = pair_bank if choice["shape"]=="relative" else fragment_bank
        rles,fields = method(info,base,owners,q,image,probability,shape_model)
        order = rank_replacements(fields,choice["shape"],choice["shape_rule"])
        keep,accepted = replace(keep,fields,order)
        alternate = [rle for rle,use in zip(rles,accepted,strict=True) if use]
        if alternate:
            rescue = np.empty(0,int)
    output = [rle for rle,use in zip(base,keep,strict=True) if use]
    output += alternate+[bank.rles[i] for i in rescue]
    return output,base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,default=MODEL)
    parser.add_argument("--preset",type=Path,default=PRESET)
    parser.add_argument("--images",type=Path,default=TEST_IMAGES)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    paths = list_images(args.images)
    if not paths:
        raise ValueError(f"No images in {args.images}")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_locked(device,args.checkpoint,args.preset)
    model,_ = load_checkpoint(args.checkpoint,device)
    predictions = {}
    for path in tqdm(paths):
        image = load_gray(path)
        info,prob,peaks,embedding = prediction_inputs(model,image,device,state)
        masks,_ = edit(info,image,prob,peaks,embedding,state)
        predictions[path.stem] = [mask_to_counts(coco.decode(mask)) for mask in masks]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    write_submission(predictions,args.out)
    print(validate_submission(args.out,[path.stem for path in paths]))


if __name__ == "__main__":
    main()
