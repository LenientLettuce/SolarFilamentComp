"""Optional experimental size/proximity filtering of input crop selectors."""
import cv2
import numpy as np
import torch

from pipeline.components import (centered_seed_coords, select_component_mask, seed_regions,
                                 filter_small_components, restrict_groups)
from pipeline.predict import selected_tile_coords, blend_window


def plan_variants(image, base, strong, groups):
    near_base, base_stats = filter_small_components(base)
    near_seeds, seed_stats = filter_small_components(strong)
    hard_base, _ = filter_small_components(base, neighbor_gap=0)
    hard_seeds, _ = filter_small_components(strong, neighbor_gap=0)
    for name, mask, selected_groups in [
        ('baseline', base, groups),
        ('base_near100', near_base, groups),
        ('seeds_near100', base, restrict_groups(groups, near_seeds)),
        ('both_near100', near_base, restrict_groups(groups, near_seeds)),
        ('both_hard100', hard_base, restrict_groups(groups, hard_seeds)),
    ]:
        coords = selected_tile_coords(mask)
        nbase = len(coords)
        coords += centered_seed_coords(image.shape, selected_groups, coords, 32, 256)
        yield name, coords, dict(base_crops=nbase, seed_crops=len(coords)-nbase,
                                 total_crops=len(coords), seed_groups=len(selected_groups),
                                 **{f'base_{k}': v for k,v in base_stats.items()},
                                 **{f'seeds_{k}': v for k,v in seed_stats.items()})


@torch.inference_mode()
def infer_plans(model, image, plans, device='cuda', batch_size=4):
    """Infer the union once, then Hann-blend each plan using its own crop set."""
    model.eval()
    coords = list(dict.fromkeys(c for plan in plans.values() for c in plan))
    tiles = {}
    pixels = torch.tensor(image, dtype=torch.float32).div_(255.)
    for offset in range(0, len(coords), batch_size):
        chunk = coords[offset:offset+batch_size]
        batch = torch.stack([pixels[y:y+256, x:x+256] for y,x in chunk]).unsqueeze(1).to(device)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=str(device).startswith('cuda')):
            probs = torch.sigmoid(model(batch).float())
            probs += torch.sigmoid(model(batch.flip(-1)).float()).flip(-1)
            probs += torch.sigmoid(model(batch.flip(-2)).float()).flip(-2)
            probs /= 3
        tiles.update(zip(chunk, probs[:, 0].float().cpu().numpy()))
    window = blend_window(256, 128)
    outputs = {}
    for name, plan in plans.items():
        total = np.zeros(image.shape, 'float32')
        weight = np.zeros(image.shape, 'float32')
        for y,x in plan:
            total[y:y+256, x:x+256] += tiles[(y,x)]*window
            weight[y:y+256, x:x+256] += window
        outputs[name] = np.divide(total, weight, out=np.zeros_like(total), where=weight>0)
    return outputs, len(coords)


def predict_strict_probability(model, image, device='cuda', selection='base_near100',
                               batch_size=4, component_filter=None):
    """Opt-in inference matching this experiment; production defaults are unchanged.

    selection: base_near100, seeds_near100, both_near100, or both_hard100.
    Uses native 256px crops, 32 seed-crop budget and production three-view TTA.
    The returned float32 map can use the original output area filtering or the
    separately tested probability_to_bridged_instances postprocessor.
    """
    if selection not in ('base_near100', 'seeds_near100', 'both_near100', 'both_hard100'):
        raise ValueError('Unknown stricter input selection')
    base = select_component_mask(image, **(component_filter or {}))
    strong, _, groups = seed_regions(image)
    gap = 0 if selection == 'both_hard100' else 12
    if selection in ('base_near100', 'both_near100', 'both_hard100'):
        base, _ = filter_small_components(base, neighbor_gap=gap)
    if selection in ('seeds_near100', 'both_near100', 'both_hard100'):
        strong, _ = filter_small_components(strong, neighbor_gap=gap)
        groups = restrict_groups(groups, strong)
    coords = selected_tile_coords(base)
    coords += centered_seed_coords(image.shape, groups, coords, 32, 256)
    maps, _ = infer_plans(model, image, {selection: coords}, device, batch_size)
    return maps[selection]
