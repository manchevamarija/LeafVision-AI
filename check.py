"""CPU smoke test for all three shipped classifiers, Grad-CAM and segmentation."""
from pathlib import Path
import numpy as np,torch,json,hashlib,time
from PIL import Image
from core import ROOT,load_model,predict,gradcam,segment,head_checkpoint
from train import metrics
from verify_package import verify
r=verify();torch.set_num_threads(4)
labels=head_checkpoint()['labels'];d=np.load(ROOT/'models/replay_features.npz',allow_pickle=False)
assert d['labels'].tolist()==list(labels)
assert d['x'].shape==(3800,1280)
assert np.bincount(d['y'][d['tr']]).tolist()==[80]*38
assert np.bincount(d['y'][~d['tr']]).tolist()==[20]*38
assert not set(d['groups'][d['tr']])&set(d['groups'][~d['tr']])
im=Image.new('RGB',(256,256),(40,130,55))
checks={};m=None
for name,path in [('advanced11d',ROOT/'outputs/advanced38.pt'),('baseline',ROOT/'head38.pt'),('adapted11c',ROOT/'outputs/adapted_head38.pt')]:
    model=load_model(path);assert list(model[2])==list(labels)
    p=predict(model,im);assert p.shape==(38,) and np.isfinite(p).all() and abs(p.sum()-1)<1e-5
    q=predict(model,im,True);assert q.shape==(38,) and np.isfinite(q).all() and abs(q.sum()-1)<1e-5
    rgb,cam,i,ok=gradcam(model,im,int(p.argmax()));assert cam.shape==(160,160) and np.isfinite(cam).all()
    checks[name]={'single_view':'PASS','multi_view':'PASS','gradcam':'PASS','sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    if name=='baseline':
        with torch.no_grad():m=metrics(model[1](torch.from_numpy(d['x'][~d['tr']])),torch.from_numpy(d['y'][~d['tr']]),labels)
    print('PASS',name,flush=True)
    del model
rgb,leaf,lesion,suspect,overlay=segment(im);assert lesion.shape==(256,256) and overlay.shape==(256,256,3)
result={'runtime_checks':'PASS','classifier_checks':checks,'segmentation':'PASS','cached_baseline_validation':m,'note':'Synthetic smoke test is not accuracy data; independent field test still required.'}
(ROOT/'outputs'/'check_report.json').write_text(json.dumps(result,indent=2))
print('PASS all model paths, Grad-CAM, segmentation, cached baseline validation.')
