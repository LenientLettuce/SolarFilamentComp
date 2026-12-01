from runtime import *
from combined_model import cache_pool
from pipeline.evaluate import score


def test_inherited_pool_and_selection_reproduce_frozen_pipeline():
    torch.set_num_threads(1); cv2.setNumThreads(1)
    name=read_json(BETTER/'manifest.json')['validation_files'][0]
    priors,model= Priors(),CombinedRanker()
    config=inherited()
    with np.load(BETTER/'cache'/f'{identity(name)}.npz') as saved:
        image,maps=saved['image'],saved['maps']
    probability=np.load(BETTER/'cache'/f'{identity(name)}.gate.npy')
    actual,features=pool(image,maps,probability,config,priors)
    expected,reference=cache_pool(name,config['gate']['threshold'],priors)
    assert [c.mask['counts'] for c in actual]==[c.mask['counts'] for c in expected]
    np.testing.assert_array_equal(features,reference)
    result=frame(model,actual,features,config).select(config['cutoff'],config['edit_margin'])
    original=model.select(expected,reference)
    assert [m['counts'] for m,_ in result]==[m['counts'] for m,_ in original]


def test_source_minimum_survives_final_selection_and_overlap_resolution():
    config=inherited()
    config['experts']['base']['min_area']=25
    a=np.zeros((32,32),np.uint8); a[2:9,2:9]=1
    b=np.zeros_like(a); b[7:16,7:16]=1
    def candidate(mask,source,anchor):
        return Candidate(rle.encode(np.asfortranarray(mask)),np.zeros(46,np.float32),anchor,source,-1,'original')
    candidates=[candidate(a,0,0),candidate(b,1,1)]
    selected=ConfiguredFrame(candidates,np.array([.9,.8]),config).select(.1,None)
    assert len(selected)==1 and selected[0][1].primary==0
    assert int(rle.area(selected[0][0]))==49


def test_low_supported_bridge_and_disable_have_different_masks():
    probability=np.zeros((48,48),np.float32)
    probability[10:20,4:14]=.9; probability[10:20,18:28]=.9
    probability[14:16,14:18]=.32
    config=dict(threshold=.4,min_area=50,bridge=dict(DEFAULT_BRIDGE))
    assert len(instances(probability,config))==1
    config['bridge']['enabled']=False
    assert len(instances(probability,config))==2


def test_cached_features_recompute_cross_source_support_after_settings_change():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    name=read_json(BETTER/'manifest.json')['validation_files'][0]
    with np.load(BETTER/'cache'/f'{identity(name)}.npz') as saved:
        image,maps=saved['image'],saved['maps']
    probability=np.load(BETTER/'cache'/f'{identity(name)}.gate.npy')
    config=inherited();cache={}
    experts=build_experts(maps,image,config['experts'],cache)
    cached_enhanced(experts,cache)
    config['experts']['small'].update(threshold=.45,min_area=50)
    config['experts']['large']['bridge']['enabled']=False
    experts=build_experts(maps,image,config['experts'],cache)
    np.testing.assert_array_equal(cached_enhanced(experts,cache),enhanced_features(experts))
    masks=instances(probability,config['gate'])
    a,x=cached_gate_features(masks,image,maps,probability,experts,cache)
    b,y=gate_component_features(masks,image,maps,probability,experts)
    np.testing.assert_array_equal(x,y)
    assert [c.mask['counts'] for c in a]==[c.mask['counts'] for c in b]
