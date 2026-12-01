import numpy as np

from inference_round4.fusion import select


def test_contour_alternatives_from_distinct_owners_cannot_overlap():
    current = np.array([True,True,False])
    templates = dict(owners=np.array([0,1,2]),gain=np.array([.05,.08,.10]),
                     bits=np.array([1,1,1]),conflict=np.ones((3,3),bool))
    old, new = select(current,templates,.015,0)
    np.testing.assert_array_equal(old,[True,False,False])
    np.testing.assert_array_equal(new,[False,True,False])


def test_contour_profile_mask_and_minimum_gain_are_respected():
    current = np.array([True])
    templates = dict(owners=np.array([0,0]),gain=np.array([.11,.02]),
                     bits=np.array([2,1]),conflict=np.ones((2,2),bool))
    old,new = select(current,templates,.025,0)
    np.testing.assert_array_equal(old,[True])
    assert not new.any()
