"""Run the frozen Nightmare router and ranker with SPINE-trained segmentation models."""

from pathlib import Path
import sys

import cv2
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "standalone ranker 2x"))

from MOAB.ensemble import selected_indices
from MOAB.filament_candidates import predict_members
from MOAB.routing_backend import load_router, sha256
from MOAB.segmenters import load_models
from MOAB.storage import read_json
from ranker2x import Ensemble, MEMBERS, SOURCE, expert_candidates, frame, verify_dependencies
from spine_contrast import DEFAULT_CHECKPOINT, enhance_spine_contrast
from spine_proposal import checkpoint_model

RANKER = HERE / "standalone ranker 2x" / "run_001"
BUNDLE = HERE / "SPINE Nightmare"


class RoutedTiles:
    def __init__(self, indices):
        self.indices = indices

    def select_indices(self, image, threshold, device):
        return self.indices


class SpineNightmare:
    def __init__(self, model_directory=BUNDLE, device=None, ranker_directory=RANKER):
        torch.set_num_threads(2)
        cv2.setNumThreads(2)
        torch.backends.cudnn.benchmark = False
        verify_dependencies(RANKER)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ranker_directory = Path(ranker_directory)
        self.manifest = read_json(ranker_directory / "manifest.json")
        saved = torch.load(ranker_directory / "ranker.pth", map_location="cpu", weights_only=True)
        if (saved["manifest_sha256"] != sha256(ranker_directory / "manifest.json")
                or saved["dependencies"] != self.manifest["dependencies"]):
            raise ValueError("The frozen ranker does not match its training manifest.")
        if ranker_directory != RANKER:
            model_hashes = {name: sha256(Path(model_directory) / name / "best_model.pth")
                            for name in MEMBERS}
            if (self.manifest["dependencies"]["models"] != model_hashes
                    or self.manifest["dependencies"]["spine_checkpoint"] != sha256(DEFAULT_CHECKPOINT)
                    or self.manifest["dependencies"]["spine_recipe"] != sha256(HERE / "spine_contrast.py")):
                raise ValueError("The fine-tuned ranker expects different segmenters or preprocessing.")
        self.ranker = Ensemble(saved)
        self.selector = saved["config"]
        self.router, self.cutoff = load_router(SOURCE, self.device)
        self.models = load_models(model_directory, self.device)
        for model in self.models:
            model.to(memory_format=torch.channels_last).eval().requires_grad_(False)
        self.spine = None

    @torch.inference_mode()
    def probability_maps(self, raw, enhanced=None):
        # The frozen router and ranker descriptors retain their original grayscale input.
        indices = selected_indices(self.router, self.cutoff, raw, self.device)
        if enhanced is None:
            if self.spine is None:
                state = torch.load(DEFAULT_CHECKPOINT, map_location="cpu", weights_only=True)
                self.spine = checkpoint_model(state, self.device)
            enhanced = enhance_spine_contrast(raw, self.spine, self.device)
        return predict_members(enhanced, RoutedTiles(indices), self.cutoff,
                               self.models, self.device, batch_size=6)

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
