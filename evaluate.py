"""External evaluation + paired corruption checks for labeled images in test manifest.
No tuning on the test set. User is responsible for independent labels and source groups."""
import argparse,csv,json,io,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageEnhance,ImageFilter
import torch
from core import ROOT,load_model,image_open,predict
from train import metrics
def alter(im,k,seed):
    if k=='original':return im
    if k=='dark':return ImageEnhance.Brightness(im).enhance(.65)
    if k=='bright':return ImageEnhance.Brightness(im).enhance(1.35)
    if k=='blur':return im.filter(ImageFilter.GaussianBlur(1.5))
    if k=='rotate':return im.rotate(15,resample=Image.Resampling.BICUBIC,fillcolor=(128,128,128))
    if k=='jpeg':
        b=io.BytesIO();im.save(b,format='JPEG',quality=35);b.seek(0);return image_open(b)
    rng=np.random.default_rng(seed);return Image.fromarray(np.clip(np.asarray(im).astype(float)+rng.normal(0,10,(im.height,im.width,3)),0,255).astype(np.uint8))
def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--robustness',action='store_true');a=p.parse_args()
    f=Path(a.manifest).resolve()
    with f.open(encoding='utf-8-sig',newline='') as fp:rows=[r for r in csv.DictReader(fp) if r['split']=='test']
    if not rows:raise ValueError('Need independently labeled test rows; no test results created')
    seen=set();dev=set()
    report=ROOT/'outputs/training_report.json'
    if report.is_file():dev=set(json.loads(report.read_text(encoding='utf8')).get('development_image_hashes',[]))
    advanced_report=ROOT/'outputs/advanced_report.json'
    if advanced_report.is_file():dev.update(json.loads(advanced_report.read_text(encoding='utf8')).get('development_image_hashes',[]))
    for r in rows:
        if not r.get('source','').strip():raise ValueError('Missing source provenance')
        digest=hashlib.sha256((f.parent/r['path']).read_bytes()).hexdigest()
        if digest in seen or digest in dev:raise ValueError('Duplicate or development-test overlap: '+r['path'])
        seen.add(digest)
    base=load_model();models={'baseline':base}
    candidate=ROOT/'outputs/adapted_head38.pt'
    if candidate.is_file():models['adapted']=load_model(candidate)
    advanced=ROOT/'outputs/advanced38.pt'
    if advanced.is_file() and advanced_report.is_file():
        ar=json.loads(advanced_report.read_text(encoding='utf8'))
        if ar.get('selected') and hashlib.sha256(advanced.read_bytes()).hexdigest()==ar.get('checkpoint_sha256'):models['advanced11d']=load_model(advanced)
    labs=base[2];y=torch.tensor([labs.index(r['label']) for r in rows]);conditions=['original','dark','bright','blur','rotate','jpeg','noise'] if a.robustness else ['original']
    out={};predictions=[]
    for name,model in models.items():
        assert model[2]==labs
        out[name]={}
        for k in conditions:
            scores=[]
            for i,r in enumerate(rows):
                im=image_open(f.parent/r['path']);q=predict(model,alter(im,k,2027+i));scores.append(q)
                predictions.append([r['path'],r['label'],name,k,labs[int(q.argmax())],float(q.max())])
            out[name][k]=metrics(torch.tensor(np.stack(scores)),y,labs)
    dest=ROOT/'outputs';dest.mkdir(exist_ok=True)
    (dest/'external_report.json').write_text(json.dumps({'n':len(rows),'results':out,'note':'Independence and labels require provenance verification; do not tune using these results.'},indent=2),encoding='utf8')
    with (dest/'external_predictions.csv').open('w',newline='',encoding='utf8') as fp:
        w=csv.writer(fp);w.writerow(['path','actual','model','condition','prediction','score']);w.writerows(predictions)
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
