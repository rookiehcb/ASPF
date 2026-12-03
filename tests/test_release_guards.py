import numpy as np
import pytest
from aspf.preprocessing import validate_complete_arrivals
from aspf.evaluation import common_prediction_mask

def test_complete_feedback():
    np.testing.assert_array_equal(validate_complete_arrivals([30,31],[60,65]),[60,65])

@pytest.mark.parametrize('issue,arrival', [
    ([30,31],[59,65]), ([30,31],[60.5,65]), ([30,31],[np.nan,65]),
    ([30,31],[60]), ([31,30],[65,60]), ([30,31],[[60],[65]])
])
def test_invalid_feedback(issue, arrival):
    with pytest.raises(ValueError):
        validate_complete_arrivals(issue,arrival)

def test_common():
    y=np.ones((3,3))
    a=y.copy()
    b=y.copy()
    a[0,0]=np.nan
    b[1,1]=np.inf
    with pytest.warns(RuntimeWarning,match='Excluded 2 of 3'):
        good=common_prediction_mask(y,{'a':a,'b':b})
    np.testing.assert_array_equal(good,[False,False,True])

@pytest.mark.parametrize('pred',[{'a':np.full((3,3),np.nan)},{'a':np.ones((3,2))},{}])
def test_invalid_predictions(pred):
    with pytest.raises(ValueError):
        common_prediction_mask(np.ones((3,3)),pred)
