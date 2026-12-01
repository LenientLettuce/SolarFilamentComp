import numpy as np

from inference_round5.combine import replace


def test_replacement_keeps_other_overlapping_alternatives_out():
    keep = np.array([True,True,False])
    fields = dict(owners=np.array([2,1,0]),
                  conflict=np.array([[1,0,0],[0,1,1],[0,1,1]],bool))
    original,alternate = replace(keep,fields,np.array([0,1,2]))
    np.testing.assert_array_equal(original,[True,False,False])
    np.testing.assert_array_equal(alternate,[False,True,False])


def test_two_independent_replacements_can_survive():
    fields = dict(owners=np.array([0,1]),conflict=np.eye(2,dtype=bool))
    original,alternate = replace(np.ones(2,bool),fields,np.array([0,1]))
    assert not original.any()
    assert alternate.all()
