"""No dependencies: check uploaded model hashes and stored model-selection gates."""
from pathlib import Path
import hashlib,json,zipfile,csv,io
ROOT=Path(__file__).resolve().parent
def manifest_matches(raw,expected):
    # Git may have converted the original CSV from CRLF to LF.
    lf=raw.replace(b'\r\n',b'\n')
    return any(hashlib.sha256(data).hexdigest()==expected for data in (lf,lf.replace(b'\n',b'\r\n')))

def verify():
    out=ROOT/'outputs';r=json.loads((out/'advanced_report.json').read_text(encoding='utf8'))
    for n,k in [('advanced38.pt','checkpoint_sha256'),('adapted_head38.pt','initial_sha256')]:
        p=out/n
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r[k],f'Hash mismatch: {n}'
        with zipfile.ZipFile(p) as z:assert z.testzip() is None and any(n.endswith('/data.pkl') for n in z.namelist())
        print('PASS model hash and archive CRC',n)
    s=r['selected'];t=r['thresholds']
    def passes(v):
        p=v['plantvillage_validation'];d=v['plantdoc_validation']
        return p['top1']>=t['pv_top1_min'] and d['top1']>=t['pd_top1_min'] and d['macro_f1_present']>t['pd_f1_strictly_above']
    assert passes(s)
    assert s==max((v for v in r['history'] if passes(v)),key=lambda v:v['plantdoc_validation']['macro_f1_present'])
    assert len(r['history'])==6 and r['train']['pv']==3040 and r['train']['pv_classes']==38
    assert r['validation']=={'pv':760,'field':199}
    assert r['independent_test_evaluated'] is False
    print('PASS selection gates; selected epoch',s['epoch'])
    print('PASS stored 11D development evidence; external test is a separate frozen report.')
    ext=ROOT/'results'/'plantwild'
    if ext.is_dir():
        er=json.loads((ext/'external_report.json').read_text(encoding='utf8'))
        raw=(ext/'manifest.csv').read_bytes()
        assert manifest_matches(raw,er['protocol']['manifest_sha256'])
        rows=list(csv.DictReader(io.StringIO(raw.decode('utf8'))))
        labels={v['sha256']:v['label'] for v in rows}
        assert len(rows)==len(labels)==er['protocol']['n']==580
        assert not set(labels)&set(r['development_image_hashes'])
        with (ext/'predictions.csv').open(encoding='utf8',newline='') as f:pred=list(csv.DictReader(f))
        assert len(pred)==3*len(rows)
        for name,model in [('baseline',ROOT/'head38.pt'),('adapted11c',out/'adapted_head38.pt'),('advanced11d',out/'advanced38.pt')]:
            assert hashlib.sha256(model.read_bytes()).hexdigest()==er['model_hashes'][name]
            q=[v for v in pred if v['model']==name]
            assert len(q)==580 and set(v['sha256'] for v in q)==set(labels)
            assert all(v['actual']==labels[v['sha256']] for v in q)
            assert sum(v['actual']==v['predicted'] for v in q)==er['results'][name]['correct']
            assert sum(v['actual'] in [a['label'] for a in json.loads(v['top5'])] for v in q)==round(er['results'][name]['top5']*len(q))
        print('PASS frozen external evidence: manifest, model hashes, 1740 predictions and Top-1/Top-5 arithmetic.')
    return r
if __name__=='__main__':verify()
