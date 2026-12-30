"""Recover the exact original 80/20 image subset, no new split."""
import hashlib, json, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
import numpy as np
from core import ROOT,image_open
URL='https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/'
def recover(d):
    dest=ROOT/'data'/'plantvillage_replay'
    def get(i):
        rel=PurePosixPath(str(d['paths'][i]))
        label=str(d['labels'][d['y'][i]])
        if rel.parts[:3]!=('raw','color',label) or len(rel.parts)!=4 or '..' in rel.parts:
            raise ValueError(f'Invalid original path: {rel}')
        p=dest.joinpath(*rel.parts)
        p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():
            try: image_open(p)
            except Exception: p.unlink()
        if not p.exists():
            url=URL+urllib.parse.quote(str(rel),safe='/')
            for attempt in range(4):
                try:
                    req=urllib.request.Request(url,headers={'User-Agent':'LeafVision-academic/1.0'})
                    with urllib.request.urlopen(req,timeout=45) as f: data=f.read(10_000_001)
                    if len(data)>10_000_000:raise ValueError('Unexpected image size')
                    tmp=p.with_suffix(p.suffix+'.part')
                    tmp.write_bytes(data);image_open(tmp);tmp.replace(p)
                    break
                except Exception:
                    if attempt==3:raise
                    time.sleep(2**attempt)
        return i,{'path':str(p),'label':label,'split':'train' if d['tr'][i] else 'val','source':'PlantVillage-original-replay','sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'group':str(d['groups'][i])}
    rows=[None]*len(d['y']); errors=[]
    print(f'Recovering {len(rows)} exact original PlantVillage images (existing files reused)',flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs={pool.submit(get,i):i for i in range(len(rows))}
        for k,job in enumerate(as_completed(jobs),1):
            try:i,r=job.result();rows[i]=r
            except Exception as e:errors.append(f"{d['paths'][jobs[job]]}: {e}")
            if k%200==0 or k==len(rows):print(f'PlantVillage {k}/{len(rows)} | errors {len(errors)}',flush=True)
    if errors:
        (ROOT/'outputs'/'replay_download_errors.txt').write_text('\n'.join(errors),encoding='utf8')
        raise RuntimeError('Incomplete replay download. Rerun to resume; see outputs/replay_download_errors.txt')
    return rows
