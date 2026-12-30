"""CPU head adaptation with replay of all 38 original PlantVillage training classes."""
import argparse,csv,json,hashlib,random,sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler
from core import ROOT,load_model,head_checkpoint,image_open,PREP,AUG

OUT=ROOT/'outputs';OUT.mkdir(exist_ok=True)
# Conservative exclusions for ambiguous source class names, not verified diagnoses.
AMBIGUOUS={'Apple___Cedar_apple_rust','Pepper,_bell___Bacterial_spot','Corn_(maize)___Northern_Leaf_Blight','Tomato___Tomato_Yellow_Leaf_Curl_Virus'}
def records(path,labels):
    path=Path(path).resolve();rows=[];seen={}
    with path.open(encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f)
        if not {'path','label','split','source'}.issubset(rd.fieldnames or []):raise ValueError('Manifest must contain path,label,split,source')
        for r in rd:
            if r['label'] not in labels or r['split'] not in ('train','val','test') or not r['source'].strip():raise ValueError(str(r))
            if r['source'].lower().startswith('plantdoc') and r['label'] in AMBIGUOUS:continue
            p=Path(r['path']);p=(path.parent/p).resolve()
            if not p.is_file():raise FileNotFoundError(p)
            image_open(p)
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            if h in seen:raise ValueError('Duplicate image in manifest: '+str(p))
            seen[h]=r['split'];rows.append({**r,'path':str(p)})
    return rows
def metrics(logits,y,labels):
    p=logits.argmax(1); y=y.long(); seen=y.unique().tolist(); f=[]
    for i in seen:
        tp=((p==i)&(y==i)).sum().item();fp=((p==i)&(y!=i)).sum().item();fn=((p!=i)&(y==i)).sum().item()
        f.append(2*tp/max(1,2*tp+fp+fn))
    crops=torch.tensor([sorted(set(a.split('___')[0] for a in labels)).index(a.split('___')[0]) for a in labels])
    return {'n':len(y),'classes_present':len(seen),'top1':float((p==y).float().mean()),'top5':float((logits.topk(5,1).indices==y[:,None]).any(1).float().mean()),'macro_f1_present':sum(f)/len(f),'crop_accuracy':float((crops[p]==crops[y]).float().mean())}
def features(backbone,rows,labels,augment=False):
    xs=[];ys=[]
    with torch.inference_mode():
        for i in range(0,len(rows),16):
            batch=rows[i:i+16]; imgs=[image_open(r['path']) for r in batch]
            x=backbone(torch.stack([(AUG if augment else PREP)(im) for im in imgs])).clone()
            xs.append(x);ys.extend(labels.index(r['label']) for r in batch)
            if i%160==0:print('Feature extraction',i,'/',len(rows),flush=True)
    # Clone outside inference mode to allow training head.
    return torch.cat(xs).clone(),torch.tensor(ys)
def main():
    if (ROOT/'RELEASE_ROOT').exists():raise RuntimeError("Published models are frozen. Copy the repository to a separate experimental folder and remove RELEASE_ROOT there before training.")
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--epochs',type=int,default=20);a=ap.parse_args()
    torch.manual_seed(42);random.seed(42);np.random.seed(42);torch.set_num_threads(min(4,torch.get_num_threads()))
    b,h,labels=load_model(); rows=records(a.manifest,labels)
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
    if not train or not val:raise ValueError('Need nonempty field training and validation')
    d=np.load(ROOT/'models/replay_features.npz',allow_pickle=False)
    assert d['labels'].tolist()==list(labels) and d['x'].shape==(3800,1280)
    assert not set(d['groups'][d['tr']])&set(d['groups'][~d['tr']])
    # Old train only as replay; old validation kept separate for retention checks.
    rx=torch.from_numpy(d['x'][d['tr']]);ry=torch.from_numpy(d['y'][d['tr']])
    vx=torch.from_numpy(d['x'][~d['tr']]);vy=torch.from_numpy(d['y'][~d['tr']])
    assert set(ry.tolist())==set(range(38))
    fx,fy=features(b,train,labels);ax,ay=features(b,train,labels,True);tx,ty=features(b,val,labels)
    x=torch.cat([rx,fx,ax]);y=torch.cat([ry,fy,ay])
    # Balanced class sampling within replay/field domains, equal total sampling mass.
    def weights(yy):
        c=Counter(yy.tolist());return [1/(len(c)*c[int(i)]) for i in yy]
    w=weights(ry)+weights(torch.cat([fy,ay]))
    dl=DataLoader(TensorDataset(x,y),batch_size=128,sampler=WeightedRandomSampler(w,len(y),replacement=True))
    with torch.no_grad():base={'plantvillage_validation':metrics(h(vx),vy,labels),'plantdoc_validation':metrics(h(tx),ty,labels)}
    print('BASELINE',json.dumps(base),flush=True)
    opt=torch.optim.AdamW(h.parameters(),lr=.0005,weight_decay=.01);hist=[];best=-1;selected=None
    pending=OUT/'pending_head38.pt'
    pending.unlink(missing_ok=True)
    for ep in range(1,a.epochs+1):
        h.train();losses=[]
        for xx,yy in dl:
            opt.zero_grad();l=nn.functional.cross_entropy(h(xx),yy);l.backward();opt.step();losses.append(float(l.detach()))
        h.eval()
        with torch.no_grad():pv=metrics(h(vx),vy,labels);pd=metrics(h(tx),ty,labels)
        item={'epoch':ep,'loss':sum(losses)/len(losses),'plantvillage_validation':pv,'plantdoc_validation':pd}
        hist.append(item);print(json.dumps(item),flush=True)
        # Model selection on validation only, not independent external test.
        if pv['top1']>=base['plantvillage_validation']['top1']-.02 and pd['macro_f1_present']>base['plantdoc_validation']['macro_f1_present'] and pd['macro_f1_present']>best:
            best=pd['macro_f1_present'];selected=item
            torch.save({'head':h.state_dict(),'labels':labels,'crop':160,'resize':182,'epoch':ep},pending)
    report={'baseline':base,'history':hist,'selected':selected,'field_train':len(train),'field_val':len(val),'field_train_classes':len(set(r['label'] for r in train)),'replay_train':len(ry),'replay_train_classes':38,'development_image_hashes':[hashlib.sha256(Path(r['path']).read_bytes()).hexdigest() for r in train+val],'independent_test_evaluated':False,'ambiguous_plantdoc_labels_excluded':sorted(AMBIGUOUS),'note':'Validation model selection; not independent final test. 2 pp retention gate, field macro F1 improvement gate. Exact file dedup only.'}
    if selected is not None: pending.replace(OUT/'adapted_head38.pt')
    (OUT/'training_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    if selected is None:
        (OUT/'adapted_head38.pt').unlink(missing_ok=True)
        print('No candidate met retention and validation improvement gates; baseline retained.')
    else: print('Saved adapted_head38.pt; experimental candidate, not independently validated.')
if __name__=='__main__':main()
