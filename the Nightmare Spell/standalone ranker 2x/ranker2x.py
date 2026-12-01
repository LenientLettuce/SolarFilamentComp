"""Exactly doubled standalone ranker; no spatial gate or combined-ranker scoring."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from expert_candidates import ConfiguredFrame, build_experts, cached_enhanced
import gzip
import hashlib
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from MOAB.storage import read_json,write_json
from MOAB.filament_candidates import Candidate
from MOAB.filament_selector import decode_candidate,encode_candidate
from MOAB.routing_backend import sha256
from pipeline import data

OUT=HERE/'run_001'
MANIFEST=OUT/'manifest.json'
CACHE=OUT/'cache'
MEMBERS=('base','small','large')
SOURCE = HERE.parent / 'MOAB_50_50_balanced_ridge_validation_20261119'
OLD_PARAMETERS=390410
TARGET_PARAMETERS=2*OLD_PARAMETERS


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


class ResidualRanker(nn.Module):
    def __init__(self, center, scale, width=128):
        super().__init__()
        self.register_buffer('center', center)
        self.register_buffer('scale', scale)
        self.stem = nn.Linear(len(center), width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                  nn.SiLU(), nn.Dropout(.15), nn.Linear(width, width)) for _ in range(2)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, x):
        x = F.silu(self.stem(((x-self.center)/self.scale).clamp(-8, 8)))
        for block in self.blocks:
            x = x + block(x)
        return self.head(x)


class DoubleRanker(ResidualRanker):
    def __init__(self,center,scale):
        super().__init__(center,scale,width=185)
        self.extra_head=nn.Sequential(nn.Linear(185,6),nn.SiLU(),nn.Linear(6,2))
        self.branch_scale=nn.Parameter(torch.ones(2))
        nn.init.normal_(self.extra_head[-1].weight,std=.001)
        nn.init.zeros_(self.extra_head[-1].bias)
        assert parameter_count(self)==156164

    def forward(self,x):
        x=F.silu(self.stem(((x-self.center)/self.scale).clamp(-8,8)))
        for block in self.blocks:
            x=x+block(x)
        return self.head(x)+self.branch_scale*self.extra_head(x)


class Ensemble:
    def __init__(self,saved):
        self.saved=saved
        self.models=[]
        for state in saved['models']:
            model=DoubleRanker(state['center'],state['scale'])
            model.load_state_dict(state);model.eval().requires_grad_(False)
            self.models.append(model)
        assert len(self.models)==5
        assert sum(parameter_count(m) for m in self.models)==TARGET_PARAMETERS

    @torch.inference_mode()
    def utility(self,candidates,features):
        if not candidates:
            return np.empty(0,np.float32)
        x=torch.from_numpy(np.asarray(features,np.float32))
        scores=[]
        for model in self.models:
            p=model(x).sigmoid()
            scores.append((p[:,0]*(.5+.5*p[:,1])).numpy())
        return np.mean(scores,axis=0)


def identity(name):
    path = data.TRAIN_IMAGES / name
    stat = path.stat()
    return hashlib.sha256(f'{path}\0{stat.st_size}\0{stat.st_mtime_ns}'.encode()).hexdigest()[:24]


def cache_paths(name):
    key=identity(name)
    return CACHE/f'{key}.npz',CACHE/f'{key}.json.gz'


def load_record(name):
    array_path,mask_path=cache_paths(name)
    with np.load(array_path) as saved:
        features,targets=saved['features'],saved['targets']
    with gzip.open(mask_path,'rt',encoding='utf-8') as handle:
        candidates=[decode_candidate(row,Candidate) for row in json.load(handle)]
    assert features.shape==(len(candidates),85)
    assert targets.shape in ((len(candidates),2),(0,2))
    return candidates,features,targets


def expert_candidates(image,maps,manifest):
    cache={}
    candidates=build_experts(maps,image,manifest['expert_config'],cache)
    features=cached_enhanced(candidates,cache)
    return candidates,features


def frame(candidates,utility,manifest):
    assert all(c.primary<3 for c in candidates),'Standalone source pool must contain only experts.'
    return ConfiguredFrame(candidates,utility,dict(experts=manifest['expert_config']))


def verify_dependencies(run_dir=OUT):
    dependencies = read_json(Path(run_dir) / 'runtime_dependencies.json')
    for relative_path, expected in dependencies.items():
        path = ROOT / relative_path
        if sha256(path) != expected:
            raise ValueError(f'Frozen dependency changed: {path}')



class Predictor:
    def __init__(self,run_dir=OUT,device=None):
        import cv2
        from MOAB.routing_backend import load_router
        from MOAB.segmenters import load_models
        torch.set_num_threads(2);cv2.setNumThreads(2)
        torch.backends.cudnn.benchmark=False
        self.run_dir=Path(run_dir)
        self.manifest=read_json(self.run_dir/'manifest.json')
        verify_dependencies(self.run_dir)
        self.saved=torch.load(self.run_dir/'ranker.pth',map_location='cpu',weights_only=True)
        if (self.saved['dependencies'] != self.manifest['dependencies']
                or self.saved['manifest_sha256'] != sha256(self.run_dir / 'manifest.json')):
            raise ValueError('Ranker checkpoint and training manifest do not match.')
        self.helper=Ensemble(self.saved)
        self.config=self.saved['config']
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.router,self.route_cutoff=load_router(SOURCE,self.device)
        self.models=load_models(SOURCE,self.device)
        for model in self.models:
            model.to(memory_format=torch.channels_last).eval().requires_grad_(False)

    @torch.inference_mode()
    def predict_details(self,image):
        from MOAB.filament_candidates import predict_members
        maps=predict_members(image,self.router,self.route_cutoff,self.models,self.device,6)
        candidates,features=expert_candidates(image,maps,self.manifest)
        selected=frame(candidates,self.helper.utility(candidates,features),self.manifest).select(**self.config)
        return [m for m,_ in selected],[MEMBERS[c.primary] for _,c in selected]

    def predict(self,image):
        return self.predict_details(image)[0]
