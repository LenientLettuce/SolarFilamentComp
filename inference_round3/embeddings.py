"""Extract coarse frozen-network descriptors from native-resolution wide crops."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from inference_round2.views import load_or_generate
from inference_round3.audit import CACHE
from inference_round3.views import proposals
from inference_study.study import MODEL, validation_cohorts
from pipeline.models import load_checkpoint
from pipeline.predict import blend_window


STEP = 8
WIDTH = 352


@torch.inference_mode()
def probe(model, image, device, centers):
    device = torch.device(device)
    h, w = image.shape
    size = WIDTH
    coords = [(min(max(round((y-size/2)/STEP)*STEP, 0), h-size),
               min(max(round((x-size/2)/STEP)*STEP, 0), w-size)) for y, x in centers]
    coords = list(dict.fromkeys(coords))
    weight = blend_window(size, size//2)
    coarse_window = cv2.resize(weight, (size//STEP, size//STEP), interpolation=cv2.INTER_AREA)
    probability = np.zeros(image.shape, np.float32)
    prob_weight = np.zeros_like(probability)
    features = np.zeros((64, h//STEP, w//STEP), np.float32)
    feature_weight = np.zeros((h//STEP, w//STEP), np.float32)
    activations = {}
    channels = model.output.weight.detach().abs().mean((0, 2, 3)).topk(32).indices

    def final_features(_module, inputs):
        activations["decoder"] = F.avg_pool2d(inputs[0].index_select(1, channels), STEP)

    def deep_features(_module, _inputs, output):
        activations["encoder"] = output[:, ::8]

    handles = [model.output.register_forward_pre_hook(final_features),
               model.encoders[-1].register_forward_hook(deep_features)]
    try:
        for start in range(0, len(coords), 2):
            chunk = coords[start:start+2]
            patches = np.stack([image[y:y+size, x:x+size] for y, x in chunk])
            batch = torch.from_numpy(patches).to(device=device, dtype=torch.float32).div_(255).unsqueeze(1)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = torch.sigmoid(model(batch).float())[:, 0]
            embedding = torch.cat((activations["decoder"], activations["encoder"]), dim=1).float().cpu().numpy()
            for (y, x), prediction, feature in zip(chunk, output.cpu().numpy(), embedding):
                pixel_region = np.s_[y:y+size, x:x+size]
                coarse = np.s_[y//STEP:(y+size)//STEP, x//STEP:(x+size)//STEP]
                probability[pixel_region] += prediction * weight
                prob_weight[pixel_region] += weight
                features[:, coarse[0], coarse[1]] += feature * coarse_window
                feature_weight[coarse] += coarse_window
    finally:
        for handle in handles:
            handle.remove()
    np.divide(probability, prob_weight, out=probability, where=prob_weight > 0)
    probability[prob_weight < .12] = 0
    np.divide(features, feature_weight, out=features, where=feature_weight > 0)
    return probability, features, feature_weight


def probe_cache(name, model, device, cohort, inputs):
    folder = CACHE / cohort / Path(name).stem
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "probe.npz"
    if not path.exists():
        image, native, centered, weight = inputs
        prob, emb, valid = probe(model, image, device, proposals(native, centered, weight))
        temporary = folder / "probe.tmp.npz"
        np.savez_compressed(temporary, probability=prob.astype(np.float16),
                            features=emb.astype(np.float16), support=valid.astype(np.float16))
        temporary.replace(path)
    with np.load(path) as data:
        return tuple(data[k].astype(np.float32) for k in ("probability", "features", "support"))


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(MODEL, device)
    names = validation_cohorts(checkpoint)["tune"]
    for i, name in enumerate(names, 1):
        inputs = load_or_generate(name, model, device, "tune")[:4]
        probe_cache(name, model, device, "tune", inputs)
        if i == 1 or i == len(names) or i % 5 == 0:
            print(f"frozen feature probes {i}/{len(names)}", flush=True)


if __name__ == "__main__":
    main()
