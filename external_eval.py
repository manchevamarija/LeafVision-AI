"""11E: evaluate three frozen classifiers on exactly the frozen PlantWild manifest."""
import csv,json,hashlib,math,time,zipfile
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from core import ROOT,load_model,image_open,predict,head_checkpoint
from external_prepare import DEST,hash_file
from verify_package import verify,manifest_matches
OUT=ROOT/'outputs'/'11E'
def ci(k,n):
    if not n:return [None,None]
    z=1.95996398454;p=k/n;den=1+z*z/n
    c=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,c-h),min(1.,c+h)]
def metric(probs,y,labels):
    ordered=np.argsort(-probs,axis=1,kind='stable');p=ordered[:,0];n=len(y)
    crops=sorted({s.split('___')[0] for s in labels})
    cm=np.zeros((len(labels),len(labels)),dtype=int);np.add.at(cm,(y,p),1)
    cropindex=np.array([crops.index(s.split('___')[0]) for s in labels])
    agg=np.stack([probs[:,cropindex==i].sum(1) for i in range(len(crops))],axis=1)
    hc=np.array([s.split('___')[1]=='healthy' for s in labels])
    good=(p==y);top5=np.any(ordered[:,:5]==y[:,None],axis=1)
    present=np.where(cm.sum(1)>0)[0]
    f1s=[float(2*cm[i,i]/max(1,cm[i].sum()+cm[:,i].sum())) for i in present]
    accepted=probs.max(1)>=.6
    result={'n':n,'classes_present':len(present),'crops_present':len(set(cropindex[y])),'correct':int(good.sum()),'top1':float(good.mean()),'top1_wilson95_descriptive':ci(int(good.sum()),n),'top5':float(top5.mean()),'macro_f1_present':float(np.mean(f1s)),'balanced_accuracy_present':float(np.mean([cm[i,i]/cm[i].sum() for i in present])),'crop_accuracy_top_class':float((cropindex[p]==cropindex[y]).mean()),'crop_accuracy_sum_scores':float((agg.argmax(1)==cropindex[y]).mean()),'healthy_vs_diseased_top_class':float((hc[p]==hc[y]).mean()),'score_ge_0_6_coverage':float(accepted.mean()),'score_ge_0_6_accuracy':float(good[accepted].mean()) if accepted.any() else None}
    rows=[{'label':labels[i],'n':int(cm[i].sum()),'correct':int(cm[i,i]),'recall':float(cm[i,i]/cm[i].sum()),'f1':f} for i,f in zip(present,f1s)]
    return result,rows,cm,good,ordered
def paired(a,b):
    only_a=int((a&~b).sum());only_b=int((b&~a).sum());n=only_a+only_b
    p=min(1.,2*sum(math.comb(n,k)*.5**n for k in range(min(only_a,only_b)+1))) if n else 1.
    return {'only_first_correct':only_a,'only_second_correct':only_b,'both_correct':int((a&b).sum()),'both_wrong':int((~a&~b).sum()),'delta_top1':float(b.mean()-a.mean()),'mcnemar_exact_p_exploratory':p}
def main():
    r=verify();protocol=json.loads((DEST/'protocol.json').read_text(encoding='utf8'))
    f=DEST/'manifest.csv'
    if not manifest_matches(f.read_bytes(),protocol['manifest_sha256']):raise ValueError('Manifest hash mismatch')
    with f.open(encoding='utf8',newline='') as fp:rows=list(csv.DictReader(fp))
    if len(rows)!=protocol['n'] or not rows:raise ValueError('Invalid sample count')
    dev=set(r['development_image_hashes']);seen=set();labs=list(head_checkpoint()['labels'])
    for s in rows:
        h=hash_file(DEST/s['path'])
        if h!=s['sha256'] or h in seen or h in dev or s['label'] not in labs or s['split']!='test':raise ValueError('Invalid test record '+s['path'])
        seen.add(h)
    y=np.array([labs.index(s['label']) for s in rows]);torch.set_num_threads(min(4,torch.get_num_threads()))
    OUT.mkdir(parents=True,exist_ok=True)
    models={'baseline':ROOT/'head38.pt','adapted11c':ROOT/'outputs/adapted_head38.pt','advanced11d':ROOT/'outputs/advanced38.pt'}
    results={};correct={};preds=[];perclass=[];hashes={}
    for name,path in models.items():
        hashes[name]=hash_file(path)
        model=load_model(path);assert list(model[2])==labs
        p=[];times=[]
        # Warm-up excluded from latency; all measurements include actual preprocessing.
        predict(model,image_open(DEST/rows[0]['path']))
        for j,s in enumerate(rows,1):
            start=time.perf_counter()
            q=predict(model,image_open(DEST/s['path']))
            times.append(time.perf_counter()-start)
            if q.shape!=(38,) or not np.isfinite(q).all() or abs(float(q.sum())-1)>1e-4:raise ValueError('Invalid probabilities')
            p.append(q)
            if j%25==0 or j==len(rows):print(name,j,'/',len(rows),flush=True)
        m,classes,cm,good,ordered=metric(np.stack(p),y,labs)
        m['cpu_decode_preprocess_inference_median_ms']=float(np.median(times)*1000)
        m['cpu_decode_preprocess_inference_p95_ms']=float(np.percentile(times,95)*1000)
        results[name]=m;correct[name]=good
        for row in classes:perclass.append({'model':name,**row})
        with (OUT/f'confusion_{name}.csv').open('w',encoding='utf8',newline='') as fo:
            w=csv.writer(fo);w.writerow(['actual/predicted',*labs]);w.writerows([l,*a.tolist()] for l,a in zip(labs,cm))
        for i,s in enumerate(rows):
            ix=ordered[i]
            preds.append([s['sha256'],s['label'],s['source'],name,labs[ix[0]],float(p[i][ix[0]]),int(good[i]),json.dumps([{ 'label':labs[k],'score':float(p[i][k])} for k in ix[:5]])])
        print(name,json.dumps(m),flush=True);del model
    comparisons={'baseline_vs_11c':paired(correct['baseline'],correct['adapted11c']),'baseline_vs_11d':paired(correct['baseline'],correct['advanced11d']),'11c_vs_11d':paired(correct['adapted11c'],correct['advanced11d'])}
    report={'protocol':protocol,'model_hashes':hashes,'results':results,'paired_comparisons':comparisons,'note':'External source, frozen models, no adaptation or selection on these outcomes; confidence intervals and paired tests descriptive/exploratory (images may be correlated). No claim of full independence or all-class coverage. 11D remains preselected regardless of test outcome.'}
    (OUT/'external_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    with (OUT/'predictions.csv').open('w',encoding='utf8',newline='') as fp:
        w=csv.writer(fp);w.writerow(['sha256','actual','source','model','predicted','score','correct','top5']);w.writerows(preds)
    with (OUT/'per_class.csv').open('w',encoding='utf8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(perclass[0]));w.writeheader();w.writerows(perclass)
    with (OUT/'summary.csv').open('w',encoding='utf8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=['model',*next(iter(results.values())).keys()]);w.writeheader();w.writerows({'model':n,**m} for n,m in results.items())
    # No images redistributed in the results ZIP.
    with zipfile.ZipFile(ROOT/'LeafVision_11E_RESULTS.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.glob('*.csv'):z.write(p,p.name)
        z.write(OUT/'external_report.json','external_report.json');z.write(f,'manifest.csv');z.write(DEST/'protocol.json','protocol.json')
    print('FINISHED. Send LeafVision_11E_RESULTS.zip',flush=True)
if __name__=='__main__':main()
