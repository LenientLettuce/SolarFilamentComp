"""Synthetic invariants for additive re-inference and candidate geometry."""
import ast
from pathlib import Path
import cv2
import nbformat
import numpy as np
from gap_reinference import candidate_pairs, prepare_proposals, repair_gaps, stride_origins


def example():
    labels = np.zeros((64,64),np.int32)
    labels[30:33,10:25] = 1
    labels[30:33,35:50] = 2
    return labels


def test_exact_gap_and_unique_raw_crop():
    labels=example(); image=np.full(labels.shape,123,np.uint8); seen=[]
    assert candidate_pairs(labels,10)==[]
    assert candidate_pairs(labels,11)[0]['distance']==11
    def predictor(crop):
        seen.append(crop.copy());return np.ones_like(crop,dtype=np.float32)
    proposals,cost=prepare_proposals(image,labels,predictor,20,64)
    assert cost['unique_crops']==1 and np.array_equal(seen[0],image)
    repaired,audit=repair_gaps(labels,proposals,11,.5)
    assert audit[0]['accepted'] and audit[0]['added_pixels']>0
    assert repaired[labels>0].all()
    assert cv2.connectedComponents(repaired.astype(np.uint8),connectivity=8)[0]==2
    unchanged,_=repair_gaps(labels,proposals,0,.5)
    np.testing.assert_array_equal(unchanged,labels>0)


def test_no_hallucinated_bridge_and_threshold_guard():
    labels=example()
    proposals,_=prepare_proposals(np.zeros(labels.shape,np.uint8),labels,
                                lambda x:np.full(x.shape,.4,np.float32),20,64)
    repaired,audit=repair_gaps(labels,proposals,20,.5)
    np.testing.assert_array_equal(repaired,labels>0)
    assert not audit[0]['accepted']


def test_directed_twelve_pixel_strides_and_raw_crop_pixels():
    image = np.arange(128*128, dtype=np.uint16).reshape(128,128).astype(np.uint8)
    labels = np.zeros(image.shape,np.int32)
    labels[60:63,40:55]=1; labels[60:63,65:80]=2
    seen=[]
    def predictor(crop):
        seen.append(crop.copy()); return np.zeros(crop.shape,np.float32)
    proposals,cost=prepare_proposals(image,labels,predictor,20,64,shift=12)
    origins=sorted({p['origin'] for p in proposals})
    assert cost['candidate_pairs']==1 and cost['unique_crops']>1
    assert len(proposals)==len(seen)
    assert [p['origin'][1] for p in proposals]==[0,12,24,36,48,60,64]
    for pair,crop in zip(proposals,seen):
        y,x=pair['origin']
        np.testing.assert_array_equal(crop,image[y:y+64,x:x+64])


def test_stride_walk_stops_on_connection_and_on_failure_cap():
    labels=np.zeros((128,128),np.int32)
    labels[60:63,40:55]=1; labels[60:63,65:80]=2
    calls=[]
    def predictor(crop):
        calls.append(1)
        return np.ones(crop.shape,np.float32)
    proposals,cost=prepare_proposals(np.zeros_like(labels,np.uint8),labels,predictor,20,64,12)
    # Initial tile cannot contain the second closest point; first shifted view can.
    assert len(calls)==2 and [p['step'] for p in proposals]==[0,1]
    assert cost['connected_pairs']==1
    proposals,cost=prepare_proposals(np.zeros_like(labels,np.uint8),labels,
                                    lambda c:np.zeros(c.shape,np.float32),20,64,12,max_steps=2)
    assert len(proposals)==3 and cost['connected_pairs']==0


def test_probability_cache_shared_without_sharing_threshold_stopping():
    labels=np.zeros((128,128),np.int32)
    labels[60:63,40:55]=1; labels[60:63,65:80]=2
    cache={}; calls=[]
    def predictor(crop):
        calls.append(1); return np.full(crop.shape,.45,np.float32)
    image=np.zeros(labels.shape,np.uint8)
    high,high_cost=prepare_proposals(image,labels,predictor,20,64,12,bridge_threshold=.6,crop_cache=cache)
    count=len(calls)
    low,low_cost=prepare_proposals(image,labels,predictor,20,64,12,bridge_threshold=.4,crop_cache=cache)
    assert len(calls)==count and low_cost['model_calls']==0
    assert high_cost['connected_pairs']==0 and low_cost['connected_pairs']==1
    assert len(low)<len(high) and low[-1]['accepted']


def test_third_object_rejected_and_unrelated_pixels_excluded():
    labels=example();labels[28:30,29:32]=3
    proposals,_=prepare_proposals(np.zeros(labels.shape,np.uint8),labels,
                                 lambda x:np.ones(x.shape,np.float32),20,64)
    pair=[p for p in proposals if (p['a'],p['b'])==(1,2)]
    repaired,audit=repair_gaps(labels,pair,20,.5)
    assert not audit[0]['accepted']
    np.testing.assert_array_equal(repaired,labels>0)
    labels[labels==3]=0
    proposals,_=prepare_proposals(np.zeros(labels.shape,np.uint8),labels,
                                 lambda x:((np.indices(x.shape)[0]>=30) & (np.indices(x.shape)[0]<=32)).astype(np.float32),20,64)
    repaired,_=repair_gaps(labels,proposals,20,.5)
    assert not repaired[:20].any() and not repaired[40:].any()


def test_notebook_compiles_and_never_trains():
    book=nbformat.read(Path(__file__).with_name('Filament_Gap_Reinference.ipynb'),4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type=='code':
            ast.parse(cell.source)
            assert '.backward(' not in cell.source and '.train(' not in cell.source
