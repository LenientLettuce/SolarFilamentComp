"""Apply the locked contour and rejection pass to the original checkpoint."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco
import torch
from tqdm.auto import tqdm

from inference_round3.guided import support
from inference_round3.lock import PRESET as PREVIOUS
from inference_round3.predict import build_candidates, candidate_quality, load_preset, select_masks, validate_hash
from inference_round4.appearance import PatchVerifier
from inference_round4.fusion import proposals, select
from inference_round4.lock import PRESET
from inference_round4.surgery import Surgery
from inference_study.study import MODEL,read
from pipeline.data import TEST_IMAGES,list_images,load_gray
from pipeline.models import load_checkpoint
from pipeline.submission import mask_to_counts,validate_submission,write_submission


def load_locked(device, checkpoint=MODEL, path=PRESET):
    config = read(path)
    validate_hash(checkpoint,config["checkpoint_sha256"])
    validate_hash(PREVIOUS,config["round3_sha256"])
    artifact = config["appearance"]
    weights = validate_hash(path.with_name(artifact["file"]),artifact["sha256"])
    appearance = PatchVerifier().to(device)
    appearance.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
    return config,load_preset(device,checkpoint),appearance.eval()


def predictions(info,image,state):
    config,previous,appearance = state
    preset,_,_,models = previous
    q = candidate_quality(info,preset,models)
    reference, current = select_masks(info,*previous,quality=q)
    rule = config["selection"]
    bank = info.bank
    pruned = Surgery(bank.areas,info.containment,current,info.features[:,80]).apply(
        q,support(info.features),rule["prune"])
    profile = rule["profile"]
    rles,templates = proposals(info,image,current,q,appearance,
                               profiles=range(4) if profile is None else (profile,))
    keep,alternate = select(pruned,templates,rule["minimum"],profile)
    assert np.array_equal(keep[(bank.areas<550)|(bank.areas>3000)],
                          current[(bank.areas<550)|(bank.areas>3000)])
    output = [bank.rles[i] for i in np.flatnonzero(keep)]
    output += [rles[i] for i in np.flatnonzero(alternate)]
    return output,reference,current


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
    output = {}
    for path in tqdm(paths):
        image = load_gray(path)
        bank = build_candidates(model,image,device,state[1])
        rles,_,_ = predictions(bank,image,state)
        output[path.stem] = [mask_to_counts(coco.decode(rle)) for rle in rles]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    write_submission(output,args.out)
    print(validate_submission(args.out,[p.stem for p in paths]))


if __name__ == "__main__":
    main()
