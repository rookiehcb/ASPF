import numpy as np
from aspf import cli
from aspf.preprocessing import read_observations, reference_roles
from aspf.features import RadioMap, build_features
from aspf.motion import forecast

def test_post_issue_observations_do_not_change_online_features(tmp_path):
    data=tmp_path/'synthetic.csv'
    cli.synthetic(data)
    frames=read_observations(data)
    bounds=(250,3600)
    radio_map=RadioMap.fit([frames[k] for k in ('example-1','example-2','example-3')],bounds)
    original=frames['example-5']
    altered=original.copy()
    issue=80
    altered.iloc[issue+1:,altered.columns.get_loc('position')]+=40
    altered.iloc[issue+1:,altered.columns.get_loc('rsrp')]-=24
    altered.iloc[issue+1:,altered.columns.get_loc('pci')]=203
    def pack(frame):
        projected=forecast(frame,[.05,.05,.05],bounds,-1)
        return build_features(frame,radio_map,projected,bounds,labels=False)
    before=pack(original)
    after=pack(altered)
    for k in before:
        np.testing.assert_array_equal(before[k][before['issue']==issue],after[k][after['issue']==issue])
    fit,val=reference_roles(before['issue'])
    assert max(before['issue'][fit])+30 < min(before['issue'][val])-29
