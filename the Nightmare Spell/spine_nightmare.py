"""Run the frozen Nightmare router and ranker with SPINE-trained segmentation models."""

from math import isfinite
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "standalone ranker 2x"))

from MOAB.ensemble import selected_indices
from MOAB.filament_candidates import predict_members
from MOAB.routing_backend import load_router, sha256
from MOAB.storage import read_json
from pipeline.data import IMAGE_SIZE
from pipeline.models import load_checkpoint
from ranker2x import Ensemble, MEMBERS, SOURCE, expert_candidates, frame, verify_dependencies
from spine_appearance import normalize
from spine_contrast import (
    DEFAULT_CHECKPOINT, contrast_inputs, enhance_component_mask, limb_corrected_frame,
    proposal_contrast_mask,
)
from spine_proposal import SPINE_REGION_SETTINGS, checkpoint_model, predict_heatmap, preprocess

RANKER = HERE / "standalone ranker 2x" / "run_001"
BUNDLE = HERE / "SPINE Nightmare"


class RoutedTiles:
    def __init__(self, indices):
        self.indices = indices

    def select_indices(self, image, threshold, device):
        return self.indices


class SpineNightmare:
    def __init__(self, model_directory=BUNDLE, device=None, ranker_directory=BUNDLE / "ranker", *,
                 expert_overrides=None, appearance_normalization=None):
        torch.set_num_threads(2)
        cv2.setNumThreads(2)
        torch.backends.cudnn.benchmark = False
        verify_dependencies(RANKER)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ranker_directory = Path(ranker_directory)
        model_directory = Path(model_directory)
        overrides = expert_overrides or {}
        if overrides.keys() - set(MEMBERS):
            raise ValueError(f"Unknown SPINE member override: {overrides.keys() - set(MEMBERS)}")
        self.appearance_member = None
        self.appearance_target = None
        if appearance_normalization is not None:
            member = appearance_normalization['member']
            center = float(appearance_normalization['target_center'])
            spread = float(appearance_normalization['target_spread'])
            if member not in MEMBERS or not (0 <= center <= 255 and isfinite(spread) and spread > 0):
                raise ValueError(f"Invalid SPINE appearance normalization: {appearance_normalization}")
            self.appearance_member = MEMBERS.index(member)
            self.appearance_target = (center, spread)
        original_paths = {name: model_directory / name / "best_model.pth" for name in MEMBERS}
        self.manifest = read_json(ranker_directory / "manifest.json")
        saved = torch.load(ranker_directory / "ranker.pth", map_location="cpu", weights_only=True)
        if (saved["manifest_sha256"] != sha256(ranker_directory / "manifest.json")
                or saved["dependencies"] != self.manifest["dependencies"]):
            raise ValueError("The frozen ranker does not match its training manifest.")
        if ranker_directory != RANKER:
            model_hashes = {name: sha256(path) for name, path in original_paths.items()}
            if (self.manifest["dependencies"]["models"] != model_hashes
                    or self.manifest["dependencies"]["spine_checkpoint"] != sha256(DEFAULT_CHECKPOINT)
                    or self.manifest["dependencies"]["spine_recipe"] != sha256(HERE / "spine_contrast.py")):
                raise ValueError("The fine-tuned ranker expects different segmenters or preprocessing.")
        self.ranker = Ensemble(saved)
        self.selector = saved["config"]
        self.router, self.cutoff = load_router(SOURCE, self.device)
        self.checkpoint_paths = original_paths.copy()
        self.members_by_radius = {}
        self.models = []
        for index, name in enumerate(MEMBERS):
            radius = SPINE_REGION_SETTINGS["max_growth_px"]
            if name in overrides:
                override = overrides[name]
                path = model_directory / override["checkpoint"]
                if sha256(path) != override["sha256"]:
                    raise ValueError(f"SPINE checkpoint hash differs for {name}: {path}")
                self.checkpoint_paths[name] = path
                radius = override["max_growth_px"]
                if type(radius) is not int or radius < 1:
                    raise ValueError(f"Expected a positive integer SPINE growth radius for {name}")
            self.members_by_radius.setdefault(radius, []).append(index)
            model, _ = load_checkpoint(self.checkpoint_paths[name], self.device)
            self.models.append(model.to(memory_format=torch.channels_last).eval().requires_grad_(False))
        self.spine = None

    @torch.inference_mode()
    def probability_maps(self, raw, enhanced=None):
        """Predict each member from its configured fill. An optional cached frame is the default fill."""
        # The frozen router and ranker descriptors retain their original grayscale input.
        if raw.shape != (IMAGE_SIZE, IMAGE_SIZE) or raw.dtype != np.uint8:
            raise ValueError(f"Expected a {IMAGE_SIZE} × {IMAGE_SIZE} uint8 grayscale GONG image")
        routed = RoutedTiles(selected_indices(self.router, self.cutoff, raw, self.device))
        default_radius = SPINE_REGION_SETTINGS["max_growth_px"]
        frames = {default_radius: enhanced} if enhanced is not None else {}
        radii_to_enhance = self.members_by_radius.keys() - frames.keys()
        disk = None
        if radii_to_enhance:
            if self.spine is None:
                state = torch.load(DEFAULT_CHECKPOINT, map_location="cpu", weights_only=True)
                self.spine = checkpoint_model(state, self.device)
            heatmap = predict_heatmap(self.spine, preprocess(raw), self.device)
            corrected, disk, _ = limb_corrected_frame(raw)
            denoised, dark_response, taper = contrast_inputs(corrected, disk)
            eligible = taper >= 0.99
            for radius in radii_to_enhance:
                settings = dict(SPINE_REGION_SETTINGS, max_growth_px=radius)
                mask = proposal_contrast_mask(heatmap, eligible, settings)
                adjusted = enhance_component_mask(denoised, dark_response, mask)
                frames[radius] = np.rint(adjusted).astype(np.uint8)
        maps = np.empty((len(MEMBERS), *raw.shape), dtype=np.float32)
        for radius, indices in self.members_by_radius.items():
            frame_pixels = frames[radius]
            standard = indices
            if self.appearance_member in indices:
                if disk is None:
                    _, disk, _ = limb_corrected_frame(raw)
                normalized, _ = normalize(frame_pixels, disk, self.appearance_target)
                member = self.appearance_member
                maps[member] = predict_members(normalized, routed, self.cutoff, [self.models[member]],
                                               self.device, batch_size=6)[0]
                standard = [index for index in indices if index != member]
            if standard:
                models = [self.models[index] for index in standard]
                maps[standard] = predict_members(frame_pixels, routed, self.cutoff, models, self.device, batch_size=6)
        return maps

    def ranked_frame(self, raw, maps, expert_config=None):
        manifest = self.manifest if expert_config is None else {"expert_config": expert_config}
        candidates, features = expert_candidates(raw, maps, manifest)
        return frame(candidates, self.ranker.utility(candidates, features), manifest)

    def predict_details(self, image):
        ranked = self.ranked_frame(image, self.probability_maps(image))
        selected = ranked.select(**self.selector)
        return [mask for mask, _ in selected], [MEMBERS[c.primary] for _, c in selected]

    def predict(self, image):
        return self.predict_details(image)[0]
