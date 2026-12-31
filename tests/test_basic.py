from io import BytesIO
import numpy as np
import pytest
from PIL import Image
from lab import analyse


@pytest.mark.parametrize('shape',[(256,256),(200,300)])
def test_analyse(shape):
    rgb=np.zeros((*shape,3),dtype=np.uint8)
    rgb[40:-40,40:-40]=(40,130,55)
    masks=analyse(rgb)
    assert len(masks)==3
    assert all(m.shape==shape and m.dtype==bool for m in masks)


def test_image_too_small():
    pytest.importorskip('torch')
    from core import image_open
    data=BytesIO()
    Image.new('RGB',(63,100)).save(data,'PNG')
    data.seek(0)
    with pytest.raises(ValueError,match='64 px'):
        image_open(data)


def test_external_statistics():
    pytest.importorskip('torch')
    from external_eval import ci,paired
    lo,hi=ci(2,4)
    assert 0<=lo<.5<hi<=1
    assert (lo,hi)==pytest.approx((.150039,.849961),abs=1e-6)
    result=paired(np.array([True,True,True,False]),np.array([False,False,False,True]))
    assert result['only_first_correct']==3
    assert result['only_second_correct']==1
    assert result['mcnemar_exact_p_exploratory']==.625


def test_metrics():
    torch=pytest.importorskip('torch')
    from train import metrics
    y=torch.tensor([0,0,0,1,1,2])
    logits=torch.eye(5)[[0,0,1,1,1,1]]
    result=metrics(logits,y,list('ABCDE'))
    assert result['top1']==pytest.approx(4/6)
    assert result['macro_f1_present']==pytest.approx((4/5+4/6+0)/3)
