from ranker2x import *
import cv2


def test_exact_double_parameters_and_all_branches_receive_gradients():
    torch.set_num_threads(1);torch.manual_seed(42)
    model=DoubleRanker(torch.zeros(85),torch.ones(85))
    assert parameter_count(model)==2*78082
    output=model(torch.randn(32,85))
    assert output.shape==(32,2)
    output.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.branch_scale.grad.abs().sum()>0
    assert model.extra_head[0].weight.grad.abs().sum()>0


def test_checkpoint_reconstruction_preserves_scores():
    torch.set_num_threads(1);torch.manual_seed(43)
    model=DoubleRanker(torch.zeros(85),torch.ones(85)).eval()
    checkpoint=dict(models=[model.state_dict() for _ in range(5)])
    ensemble=Ensemble(checkpoint)
    features=np.random.default_rng(1).normal(size=(12,85)).astype(np.float32)
    with torch.inference_mode():
        p=model(torch.from_numpy(features)).sigmoid().numpy()
    expected=p[:,0]*(.5+.5*p[:,1])
    np.testing.assert_allclose(ensemble.utility([None]*12,features),expected,rtol=1e-6)


def test_tuned_expert_features_use_only_expert_candidates():
    cv2.setNumThreads(1)
    manifest = read_json(MANIFEST)
    image = np.full((2048, 2048), 100, dtype=np.uint8)
    maps = np.zeros((3, 2048, 2048), dtype=np.float32)
    maps[0, 1000:1014, 1000:1040] = .9
    maps[1, 1002:1013, 1000:1045] = .9
    maps[2, 1025:1034, 1000:1040] = .9
    candidates, features = expert_candidates(image, maps, manifest)
    assert {candidate.primary for candidate in candidates} == {0, 1, 2}
    assert features.shape == (len(candidates), 85)
    assert np.isfinite(features).all()


def test_ranking_pairs_never_cross_image_boundaries():
    from train2x import within_image_pairs
    torch.manual_seed(44)
    ids=torch.tensor([0,0,1,1,1,2])
    pairs=within_image_pairs(ids)
    assert len(pairs)==5
    assert torch.equal(ids[pairs[:,0]],ids[pairs[:,1]])
    assert not (pairs==5).any()


def test_checkpoint_loss_weights_files_equally():
    from train2x import file_averaged_checkpoint_loss,rank_loss
    class Fixed(torch.nn.Module):
        def forward(self,x):
            return x
    logits=torch.tensor([[8.,8.],[8.,8.],[-8.,-8.]])
    targets=torch.ones((3,2))
    expected=(rank_loss(logits[:2],targets[:2]).item()+rank_loss(logits[2:],targets[2:]).item())/2
    actual=file_averaged_checkpoint_loss(Fixed(),logits,targets,[('a',0,2),('b',2,3)])
    assert abs(actual-expected)<1e-7
    assert abs(actual-rank_loss(logits,targets).item())>.1
