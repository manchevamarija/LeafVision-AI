"""11D: cached frozen prefix, real gradient updates through EfficientNet blocks 7/8.
Model selection uses development validation only; no screenshots/manual probes used."""
import argparse,copy,csv,hashlib,json,random,shutil,time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler
from core import ROOT,load_model,head_checkpoint,image_open,PREP,AUG
from train import records,metrics
from replay_images import recover
from prepare import main as find_manifest

OUT=ROOT/'outputs';OUT.mkdir(exist_ok=True)
CUT=7
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2),encoding='utf8');tmp.replace(path)
def choose_initial(explicit):
    local=OUT/'adapted_head38.pt'
    if explicit:return Path(explicit).expanduser().resolve()
    if local.exists():return local
    candidates=sorted(Path.home().joinpath('Downloads').rglob('adapted_head38.pt'),key=lambda p:p.stat().st_mtime,reverse=True)
    if candidates:
        print('Found previous 11C checkpoint:',candidates[0],flush=True)
        return candidates[0]
    print('Paste full path to previously trained adapted_head38.pt:',flush=True)
    return Path(input().strip().strip('"')).expanduser().resolve()
def cache_maps(backbone,rows,labels,name,aug=False):
    # All prefix parameters are frozen. Cache exactly the tensors entering the trainable blocks.
    key=hashlib.sha256(json.dumps({'rows':[(r['sha256'],r['label']) for r in rows],'view':aug,'seed':2027,'cut':CUT,'torch':torch.__version__,'prefix':'ImageNet1K_V1','transform':'PREP/AUG-v1'},sort_keys=True).encode()).hexdigest()
    p=OUT/'cache11d'/f'{name}-{key[:20]}.pt';p.parent.mkdir(exist_ok=True)
    if p.exists():
        z=torch.load(p,map_location='cpu',weights_only=True)
        if len(z['x'])!=len(rows) or z['key']!=key:raise ValueError('Invalid feature map cache')
        print('Reusing',name,tuple(z['x'].shape),flush=True);return z['x'],z['y']
    # Deterministic augmentations irrespective of earlier cached groups.
    random.seed(2027);torch.manual_seed(2027);np.random.seed(2027)
    prefix=backbone.features[:CUT].eval();xs=[];ys=[]
    with torch.no_grad():
        for i in range(0,len(rows),16):
            batch=rows[i:i+16];x=torch.stack([(AUG if aug else PREP)(image_open(r['path'])) for r in batch])
            xs.append(prefix(x).cpu());ys.extend(labels.index(r['label']) for r in batch)
            if i%160==0 or i+16>=len(rows):print(name,min(i+16,len(rows)),'/',len(rows),flush=True)
    x=torch.cat(xs);y=torch.tensor(ys);tmp=p.with_suffix('.tmp')
    torch.save({'x':x,'y':y,'key':key},tmp);tmp.replace(p)
    return x,y
def logits(b,h,x):
    b.eval();h.eval();out=[]
    with torch.no_grad():
        for batch in x.split(64):
            out.append(h(b.avgpool(b.features[CUT:](batch)).flatten(1)))
    return torch.cat(out)
def assess(b,h,pv,pd,labels):
    return {'plantvillage_validation':metrics(logits(b,h,pv[0]),pv[1],labels),'plantdoc_validation':metrics(logits(b,h,pd[0]),pd[1],labels)}
def main():
    if (ROOT/'RELEASE_ROOT').exists():raise RuntimeError("Published models are frozen. Copy the repository to a separate experimental folder and remove RELEASE_ROOT there before training.")
    ap=argparse.ArgumentParser();ap.add_argument('--manifest');ap.add_argument('--initial');ap.add_argument('--extra-manifest',help='Optional vetted additional real photographs, train/val only');ap.add_argument('--epochs',type=int,default=6);args=ap.parse_args()
    if args.epochs<1:raise ValueError('epochs must be positive')
    torch.manual_seed(2027);random.seed(2027);np.random.seed(2027);torch.set_num_threads(min(4,torch.get_num_threads()))
    # New attempt cannot accidentally activate a stale checkpoint.
    checkpoint=OUT/'advanced38.pt';report=OUT/'advanced_report.json'
    previous=OUT/'advanced_previous.pt'
    if checkpoint.exists():checkpoint.replace(previous)
    if report.exists():report.replace(OUT/'advanced_previous_report.json')
    initial=choose_initial(args.initial)
    if not initial.is_file():raise FileNotFoundError('Previous 11C checkpoint required: '+str(initial))
    base_b,base_h,labels=load_model()
    start=head_checkpoint(initial)
    if start['labels']!=labels:raise ValueError('11C labels mismatch')
    h=copy.deepcopy(base_h);h.load_state_dict(start['head'],strict=True)
    local=OUT/'adapted_head38.pt'
    if initial.resolve()!=local.resolve():
        shutil.copy2(initial,local)
        old_report=initial.parent/'training_report.json'
        if old_report.exists():shutil.copy2(old_report,OUT/'training_report.json')
    d=np.load(ROOT/'models/replay_features.npz',allow_pickle=False)
    assert d['labels'].tolist()==list(labels) and d['x'].shape==(3800,1280)
    assert not set(d['groups'][d['tr']])&set(d['groups'][~d['tr']])
    assert np.bincount(d['y'][d['tr']]).tolist()==[80]*38
    assert np.bincount(d['y'][~d['tr']]).tolist()==[20]*38
    rows=recover(d)
    manifest=Path(args.manifest).resolve() if args.manifest else find_manifest()
    field=[r for r in records(manifest,labels) if r['split'] in ('train','val')]
    for r in field:r['sha256']=sha(r['path'])
    pdtrain=[r for r in field if r['split']=='train'];pdval=[r for r in field if r['split']=='val']
    if not pdtrain or not pdval:raise ValueError('Need PlantDoc train and validation rows')
    extra=[]
    if args.extra_manifest:
        extra=records(args.extra_manifest,labels)
        if any(r['split']!='train' for r in extra):raise ValueError('Extra manifest: training only, never test/validation')
        for r in extra:r['sha256']=sha(r['path'])
    seen={}
    for r in rows+field+extra:
        if r['sha256'] in seen:
            # Preserve the identical original replay rows for comparable metrics.
            # Same-split PV duplicates are historical, not independent observations.
            if not (r['source']=='PlantVillage-original-replay' and seen[r['sha256']]==r['split']):
                raise ValueError('Exact duplicate across domains/splits: '+r['path'])
        seen[r['sha256']]=r['split']
    pvtrain=[r for r in rows if r['split']=='train'];pvval=[r for r in rows if r['split']=='val']
    b=base_b
    for p in b.parameters():p.requires_grad_(False)
    pv=cache_maps(b,pvval,labels,'PV-validation')
    pd=cache_maps(b,pdval,labels,'PD-validation')
    # Verify recovered original images against original cached representations.
    with torch.no_grad():
        recovered=torch.cat([b.avgpool(b.features[CUT:](x)).flatten(1) for x in pv[0].split(64)])
        original=torch.from_numpy(d['x'][~d['tr']])
        similarity=nn.functional.cosine_similarity(recovered,original,dim=1)
        parity=float((base_h(recovered).argmax(1)==base_h(original).argmax(1)).float().mean())
    print('Replay integrity: mean cosine',float(similarity.mean()),'prediction agreement',parity,flush=True)
    if float(similarity.mean())<.98 or float(similarity.min())<.90 or parity<.97:
        raise RuntimeError('Recovered PV preprocessing/features disagree with original cache. Stop; no advanced checkpoint.')
    baseline=assess(b,base_h,pv,pd,labels)
    adapted=assess(b,h,pv,pd,labels)
    print('BASELINE',json.dumps(baseline),flush=True);print('11C',json.dumps(adapted),flush=True)
    if len(pdval)!=199 or len(set(r['label'] for r in pdval))!=23:
        print('NOTE: PlantDoc validation differs from previous 199/23 run. Comparisons use current same rows.',flush=True)
    sets=[]
    for domain,rr in [('PV',pvtrain),('Field',pdtrain+extra)]:
        clean=cache_maps(b,rr,labels,domain+'-clean')
        aug=cache_maps(b,rr,labels,domain+'-aug',True)
        sets.append((torch.cat([clean[0],aug[0]]),torch.cat([clean[1],aug[1]])))
    # Train all parameters of the LAST MBConv stage and terminal conv, not only the head.
    for p in b.features[CUT:].parameters():p.requires_grad_(True)
    params=[p for p in b.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{'params':params,'lr':0.00004},{'params':h.parameters(),'lr':0.0002}],weight_decay=.01)
    weights=[]
    for x,y in sets:
        count=Counter(y.tolist());weights.extend([1/(len(count)*count[i]) for i in y.tolist()])
    x=torch.cat([s[0] for s in sets]);y=torch.cat([s[1] for s in sets])
    # One epoch samples one original-size mixed-domain dataset, augmented variants sampled too.
    dl=DataLoader(TensorDataset(x,y),batch_size=32,sampler=WeightedRandomSampler(weights,len(pvtrain)+len(pdtrain)+len(extra),replacement=True,generator=torch.Generator().manual_seed(2027)))
    del sets
    history=[];best=-1;selected=None;pending=OUT/'pending_advanced38.pt';pending.unlink(missing_ok=True)
    minimum=max(baseline['plantvillage_validation']['top1']-.02,adapted['plantvillage_validation']['top1']-.01)
    target=adapted['plantdoc_validation']['macro_f1_present']
    print('Trainable backbone parameters:',sum(p.numel() for p in params),'| gates PV >=',minimum,'PD macro F1 >',target,flush=True)
    summary={'method':'Partial fine-tuning EfficientNet-B0 features[7:] plus 38-way head; frozen prefix cached; BN running stats frozen; equal domain sampling','baseline':baseline,'adapted_11c':adapted,'history':history,'selected':None,'train':{'pv':len(pvtrain),'field':len(pdtrain),'extra':len(extra),'pv_classes':38,'field_classes':len(set(r['label'] for r in pdtrain+extra))},'validation':{'pv':len(pvval),'field':len(pdval)},'replay_cosine_mean':float(similarity.mean()),'replay_cosine_min':float(similarity.min()),'replay_prediction_agreement':parity,'trainable_backbone_parameters':sum(p.numel() for p in params),'thresholds':{'pv_top1_min':minimum,'pd_f1_strictly_above':target,'pd_top1_min':adapted['plantdoc_validation']['top1']},'development_image_hashes':list(seen),'initial_sha256':sha(initial),'independent_test_evaluated':False,'note':'Same development sets for all comparisons. Exact byte duplicates rejected, near duplicates unverified. No claim of real field coverage for all 38 classes; no calibration.'}
    for ep in range(1,args.epochs+1):
        b.eval();h.train() # BN stats and stochastic depth disabled, gradients still enabled.
        losses=[];t=time.monotonic();changed=False
        for step,(xx,yy) in enumerate(dl,1):
            opt.zero_grad(set_to_none=True)
            z=h(b.avgpool(b.features[CUT:](xx)).flatten(1));loss=nn.functional.cross_entropy(z,yy)
            loss.backward()
            if step==1:
                changed=any(p.grad is not None and bool(p.grad.abs().max()>0) for p in params)
                if not changed:raise RuntimeError('No actual gradient reached backbone')
            opt.step();losses.append(float(loss.detach()))
            if step%25==0 or step==len(dl):print(f'Epoch {ep}/{args.epochs} batch {step}/{len(dl)} loss {losses[-1]:.4f}',flush=True)
        m=assess(b,h,pv,pd,labels)
        item={'epoch':ep,'loss':sum(losses)/len(losses),'seconds':round(time.monotonic()-t,1),**m}
        history.append(item);print(json.dumps(item),flush=True)
        pdm=m['plantdoc_validation'];pvm=m['plantvillage_validation']
        if pvm['top1']>=minimum and pdm['top1']>=adapted['plantdoc_validation']['top1'] and pdm['macro_f1_present']>target and pdm['macro_f1_present']>best:
            best=pdm['macro_f1_present'];selected=item
            torch.save({'labels':labels,'crop':160,'resize':182,'head':h.state_dict(),'backbone':b.state_dict(),'epoch':ep,'format':'leafvision11d'},pending)
        summary['best_pending']=selected;dump(OUT/'advanced_progress.json',summary)
    if selected:
        pending.replace(checkpoint)
        # Verify exact full model reload before activation.
        rb,rh,rl=load_model(checkpoint);m=assess(rb,rh,pv,pd,rl)
        for domain in m:
            for metric in ('top1','macro_f1_present'):
                if abs(m[domain][metric]-selected[domain][metric])>1e-6:raise RuntimeError('Saved checkpoint validation mismatch')
        summary['selected']=selected;summary['checkpoint_sha256']=sha(checkpoint)
    summary.pop('best_pending',None);dump(report,summary)
    print('11D candidate selected.' if selected else '11D did not pass gates; keep 11C. No advanced model activated.',flush=True)
    print('Send outputs/advanced_report.json. No independent test claim.',flush=True)
if __name__=='__main__':main()
