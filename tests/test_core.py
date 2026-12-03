import numpy as np
from aspf.offset import median_offset,center_radio,map_reference,reconstruct
from aspf.models import pci_reference,select,Branch
from aspf.preprocessing import reference_roles
from aspf.experiment import folds

def test_centering_is_offset_equivariant():
    h=np.random.default_rng(6).normal(size=(4,30,6))
    h[0,-3:,1]=np.nan
    b=median_offset(h)
    shift=np.array([5,9,-3,17])
    moved=h.copy()
    moved[:,:,:2]+=shift[:,None,None]
    bm=median_offset(moved)
    np.testing.assert_allclose(center_radio(h,b),center_radio(moved,bm),atol=1e-13)
    s=np.full((4,3),-80)
    z=np.arange(12).reshape(4,3)/10
    ours=reconstruct(map_reference(s,b),z)
    moved_out=reconstruct(map_reference(s,bm),z)
    np.testing.assert_allclose(moved_out,ours+shift[:,None],atol=1e-13)

def test_selection_requires_all_endpoints_and_valid_current_pci():
    p=np.array([12.,503.,np.nan,999.,23.])
    support=np.array([[1,1,1],[1,0,1],[1,1,1],[1,1,1],[0,0,0]],bool)
    known=pci_reference(p,support)
    assert known=={12,503}
    np.testing.assert_array_equal(select(p,support,known),[True,False,False,False,False])

def test_reference_time_and_outer_run_isolation():
    keys=np.arange(29,400)
    fit,val=reference_roles(keys)
    assert keys[fit].max()+30<keys[val].min()-29
    assert folds(['A','B','C'],['A','B','C','D'])=={
        'A':['B','C'],'B':['A','C'],'C':['A','B'],'D':['A','B','C']}
