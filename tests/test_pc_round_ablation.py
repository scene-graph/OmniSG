import json
import numpy as np
import pytest
from scripts.ablate_pc_rounds import cached_verifier, select_candidates
from scripts.match_pc_round_ablation import classify


def test_candidate_filter_keeps_arrays_aligned():
    meta=[{'candidate_id':'a','view':'v1'}, {'candidate_id':'b','view':'v2'}, {'candidate_id':'c','view':'v3'}]
    arrays={'a':np.array([1,2]),'b':np.array([3]),'c':np.array([4,5])}
    out=select_candidates(meta,arrays,{'v1','v3'})
    assert [c['candidate_id'] for c in out]==['a','c']
    assert [c['point_idx'].tolist() for c in out]==[[1,2],[4,5]]
    assert len(select_candidates(meta,arrays,{'v1','v2','v3'}))==3


def test_missing_pairs_are_saved_and_never_called(tmp_path):
    hits=[];missing=[];verify=cached_verifier({'known':{'merge':True}},tmp_path,hits,missing)
    assert verify(None,[{'pair_id':'known'}],None,None)==([{'merge':True}],0)
    with pytest.raises(RuntimeError):verify(None,[{'pair_id':'missing','other':'data'}],None,None)
    assert json.loads((tmp_path/'missing_pairs.json').read_text())==[{'pair_id':'missing','other':'data'}]


def test_provenance_classification_priority_and_threshold():
    home={'label':'chair','observations':['a','b']}
    assert classify('chair',['x'],None,0,0)=='new_dropped_in_main'
    assert classify('stool',['a'],home,2,.9)=='label_changed'
    assert classify('chair',['a'],home,2,.9)=='split'
    assert classify('chair',['a','b'],home,1,.1)=='identical'
    assert classify('chair',['a'],home,1,.5)=='subset_cov_high'
    assert classify('chair',['a'],home,1,.4999)=='subset_cov_low'
