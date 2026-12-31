"""Frozen protocol 11E: external PlantWild v1 sample, no model predictions used in selection."""
import argparse, collections, hashlib, io, json, os, re, shutil, time, urllib.request, zipfile, random, csv
from pathlib import Path, PurePosixPath
import numpy as np
from PIL import Image, ImageOps
from verify_package import manifest_matches
ROOT=Path(__file__).resolve().parent
DEST=ROOT/'external11e'
URL='https://huggingface.co/datasets/uqtwei2/PlantWild/resolve/20c1686ce48c0c40b4dba7e2d6faf886010b74fd/plantwild.zip'
EXPECTED='6fe6ca45914a453e9b4907f5c2b115fc8cb8481609bd9f8f93008dabf7aca9a3'
SEED=231286
PER_CLASS=20
def sha(b):return hashlib.sha256(b).hexdigest()
def norm(s):return ' '.join(re.findall(r'[a-z0-9]+',s.lower()))
# Exact normalized alias table. "leaf" source folders designate healthy references in v1.
CROPS={'Apple':['apple'],'Blueberry':['blueberry'],'Cherry_(including_sour)':['cherry','sweet cherry','sour cherry'],'Corn_(maize)':['corn','maize'],'Grape':['grape','grapevine'],'Peach':['peach'],'Pepper,_bell':['bell pepper','pepper bell','sweet pepper'],'Potato':['potato'],'Raspberry':['raspberry'],'Soybean':['soybean','soya bean','soy bean','soyabean'],'Strawberry':['strawberry'],'Tomato':['tomato']}
ALIASES={}
def add(label,*names):
    for name in names:
        k=norm(name)
        if k in ALIASES and ALIASES[k]!=label:raise ValueError('Ambiguous alias '+name)
        ALIASES[k]=label
for label,crops in CROPS.items():
    for crop in crops:add(label+'___healthy',crop+' leaf',crop+' healthy', 'healthy '+crop, 'healthy '+crop+' leaf',crop+' healthy leaf')
add('Apple___Apple_scab','apple scab','apple apple scab')
add('Apple___Black_rot','apple black rot')
add('Apple___Cedar_apple_rust','apple cedar apple rust','cedar apple rust','apple cedar rust')
add('Cherry_(including_sour)___Powdery_mildew','cherry powdery mildew','sweet cherry powdery mildew','sour cherry powdery mildew')
add('Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot','corn gray leaf spot','maize gray leaf spot','corn grey leaf spot','maize grey leaf spot','corn cercospora leaf spot','corn cercospora leaf spot gray leaf spot')
add('Corn_(maize)___Common_rust_','corn common rust','maize common rust')
add('Corn_(maize)___Northern_Leaf_Blight','corn northern leaf blight','maize northern leaf blight','northern corn leaf blight','corn northern corn leaf blight')
add('Grape___Black_rot','grape black rot','grapevine black rot')
add('Grape___Esca_(Black_Measles)','grape esca','grape black measles','grape esca black measles','grapevine esca')
add('Grape___Leaf_blight_(Isariopsis_Leaf_Spot)','grape isariopsis leaf spot','grape leaf blight isariopsis leaf spot')
add('Orange___Haunglongbing_(Citrus_greening)','orange huanglongbing','orange haunglongbing','orange citrus greening','orange huanglongbing citrus greening','sweet orange huanglongbing','sweet orange citrus greening')
add('Peach___Bacterial_spot','peach bacterial spot','peach bacterial leaf spot')
add('Pepper,_bell___Bacterial_spot','bell pepper bacterial spot','pepper bell bacterial spot','sweet pepper bacterial spot')
add('Potato___Early_blight','potato early blight')
add('Potato___Late_blight','potato late blight')
add('Squash___Powdery_mildew','squash powdery mildew','summer squash powdery mildew','winter squash powdery mildew','zucchini powdery mildew','pumpkin powdery mildew')
add('Strawberry___Leaf_scorch','strawberry leaf scorch')
add('Tomato___Bacterial_spot','tomato bacterial spot','tomato bacterial leaf spot')
add('Tomato___Early_blight','tomato early blight')
add('Tomato___Late_blight','tomato late blight')
add('Tomato___Leaf_Mold','tomato leaf mold','tomato leaf mould')
add('Tomato___Septoria_leaf_spot','tomato septoria leaf spot','tomato septoria spot')
add('Tomato___Spider_mites Two-spotted_spider_mite','tomato two spotted spider mite','tomato two spotted spider mites')
add('Tomato___Target_Spot','tomato target spot')
add('Tomato___Tomato_Yellow_Leaf_Curl_Virus','tomato yellow leaf curl virus','tomato yellow leaf curl','tomato tomato yellow leaf curl virus')
add('Tomato___Tomato_mosaic_virus','tomato mosaic virus','tomato tomato mosaic virus')
# Source-specific broad names (e.g. apple rust, corn blight, citrus leaf) deliberately not mapped.
def archive_label(name):
    parts=PurePosixPath(name).parts
    # Folder containing image, not the filename.
    if len(parts)<2 or any(p.startswith('.') or p=='__MACOSX' for p in parts):return None
    return ALIASES.get(norm(parts[-2]))
def request(url,headers=None):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'LeafVision-academic-11E/1.0','Accept-Encoding':'identity',**(headers or {})}),timeout=120)
class RangeZip(io.RawIOBase):
    """Read only requested chunks; strict Content-Range checking, ZIP member CRC checked by zipfile."""
    def __init__(self,url):
        self.url=url;self.pos=0;self.block=1024*1024;self.cache=collections.OrderedDict();self.bytes=0
        with request(url,{'Range':'bytes=0-0'}) as r:
            m=re.fullmatch(r'bytes 0-0/(\d+)',r.headers.get('Content-Range',''))
            if r.status!=206 or not m or len(r.read(2))!=1:raise IOError('HTTP Range not supported')
            self.size=int(m[1])
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        if self.pos<0:raise ValueError('negative seek')
        return self.pos
    def get(self,i):
        if i in self.cache:self.cache.move_to_end(i);return self.cache[i]
        start=i*self.block;end=min(self.size,start+self.block)-1
        for attempt in range(3):
            try:
                with request(self.url,{'Range':f'bytes={start}-{end}'}) as r:
                    if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':raise IOError('unexpected range response')
                    b=r.read(end-start+2)
                if len(b)!=end-start+1:raise IOError('truncated range')
                break
            except Exception:
                if attempt==2:raise
                time.sleep(2**attempt)
        self.bytes+=len(b);self.cache[i]=b
        if len(self.cache)>64:self.cache.popitem(last=False)
        return b
    def read(self,n=-1):
        n=min(self.size-self.pos,n if n>=0 else self.size-self.pos)
        if n<=0:return b''
        result=[]
        while n:
            i,j=divmod(self.pos,self.block);b=self.get(i);k=min(n,len(b)-j)
            if k<=0:raise IOError('range read stalled')
            result.append(b[j:j+k]);self.pos+=k;n-=k
        return b''.join(result)
def download_full(dest):
    if dest.exists():
        if hash_file(dest)==EXPECTED:return dest
        raise ValueError('Existing PlantWild ZIP SHA256 mismatch; remove invalid archive before retry')
    temp=dest.with_suffix('.part')
    print('Downloading full official archive (~2.71 GB); please wait.',flush=True)
    h=hashlib.sha256();n=0
    with request(URL) as response,temp.open('wb') as f:
        while True:
            b=response.read(1024*1024)
            if not b:break
            f.write(b);h.update(b);n+=len(b)
            if n%(100*1024**2)==0:print('Downloaded MB',n//1024**2,flush=True)
    if h.hexdigest()!=EXPECTED:raise ValueError('Full archive SHA256 mismatch')
    temp.replace(dest);return dest
def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def open_image(data):
    with Image.open(io.BytesIO(data)) as im:
        if min(im.size)<96 or im.width*im.height>30_000_000:raise ValueError('image dimensions')
        return ImageOps.exif_transpose(im).convert('RGB')
# DCT perceptual hash plus difference hash, both computed from original decoded pixels.
D=np.cos(np.pi*(np.arange(32)+.5)[None,:]*np.arange(8)[:,None]/32)
def fingerprints(im):
    g=im.convert('L')
    a=np.asarray(g.resize((9,8),Image.Resampling.LANCZOS),dtype=np.int16)
    dh=int.from_bytes(np.packbits((a[:,1:]>a[:,:-1]).flatten()).tobytes(),'big')
    p=D@np.asarray(g.resize((32,32),Image.Resampling.LANCZOS),dtype=float)@D.T
    ph=int.from_bytes(np.packbits((p>np.median(p.flatten()[1:])).flatten()).tobytes(),'big')
    return dh,ph
def near(x,others):
    return any((x[0]^a).bit_count()<=4 or (x[1]^b).bit_count()<=5 for a,b in others)
def dev_fingerprints(known):
    # Discover only the previous LeafVision project folders in Downloads (or current directory).
    roots=[ROOT,*[p for p in (Path.home()/'Downloads').glob('LeafVision*') if p.is_dir()]]
    found={};images=0
    for root in roots:
        for base,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if d not in {'cache11d','.git','.venv','__pycache__','external11e'}]
            for name in files:
                if Path(name).suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):continue
                p=Path(base)/name
                try:
                    data=p.read_bytes();h=sha(data)
                    if h in known and h not in found:found[h]=fingerprints(open_image(data))
                    images+=1
                except (OSError,ValueError,Image.DecompressionBombError):continue
                if images%1000==0:print('Development image scan',images,'matched',len(found),'/',len(known),flush=True)
            if len(found)==len(known):break
        if len(found)==len(known):break
    print('Development hashes matched for perceptual screening:',len(found),'/',len(known),flush=True)
    return found
def collect(z,known,found,labels):
    by=collections.defaultdict(list);unknown=collections.Counter();reject=collections.Counter();accepted=[]
    for info in z.infolist():
        if info.is_dir() or PurePosixPath(info.filename).suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):continue
        label=archive_label(info.filename)
        if label in labels:by[label].append(info)
        else:unknown[PurePosixPath(info.filename).parent.name]+=1
    expected=json.loads((ROOT/'docs'/'plantwild_archive_inventory.json').read_text(encoding='utf8'))
    if set(by)!=set(expected['mapped'].values()):raise RuntimeError('Archive mapped class inventory differs from preverified 29 classes. No evaluation performed.')
    if not by:raise RuntimeError('No exact mapped PlantWild folders. No evaluation performed.')
    print('Matched source classes:',len(by),flush=True)
    # Deterministic order by seeded SHA of ZIP member path; no model results consulted.
    selected_hashes=set();selected_fp=[];dev_fp=list(found.values());seen_member=set()
    for label in sorted(by):
        count=0
        for info in sorted(by[label],key=lambda v:(sha(f'{SEED}|{v.filename}'.encode()),v.filename)):
            if count>=PER_CLASS:break
            if info.filename in seen_member:reject['repeated_archive_member']+=1;continue
            seen_member.add(info.filename)
            if re.search(r'(?:^|[ _(-])copy(?:[ )._-]|$)',PurePosixPath(info.filename).stem,re.I):reject['copy_filename']+=1;continue
            if info.file_size>25_000_000:reject['too_large']+=1;continue
            # CRC is checked by zipfile on read. Network errors propagate: no biased replacements.
            data=z.read(info);h=sha(data)
            if h in known:reject['exact_development']+=1;continue
            if h in selected_hashes:reject['exact_test']+=1;continue
            try:fp=fingerprints(open_image(data))
            except (ValueError,OSError,Image.DecompressionBombError):reject['decode_or_size']+=1;continue
            if near(fp,dev_fp):reject['perceptual_development']+=1;continue
            if near(fp,selected_fp):reject['perceptual_test']+=1;continue
            suffix=PurePosixPath(info.filename).suffix.lower()
            rel=Path('images')/label/(h+suffix);p=DEST/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
            accepted.append({'path':rel.as_posix(),'label':label,'split':'test','source':'PlantWild v1 | '+info.filename,'sha256':h,'source_archive':URL,'source_label':PurePosixPath(info.filename).parent.name})
            selected_hashes.add(h);selected_fp.append(fp);count+=1
        print(label,count,'/',PER_CLASS,flush=True)
    if not accepted:raise ValueError('No eligible images after deduplication')
    return accepted,unknown,reject,by
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--full-download',action='store_true');a=ap.parse_args()
    DEST.mkdir(exist_ok=True);manifest=DEST/'manifest.csv';protocol=DEST/'protocol.json'
    if manifest.exists() and protocol.exists():
        p=json.loads(protocol.read_text(encoding='utf8'))
        if not manifest_matches(manifest.read_bytes(),p['manifest_sha256']):raise ValueError('Frozen manifest changed')
        with manifest.open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
        if not rows or any(hash_file(DEST/r['path'])!=r['sha256'] for r in rows):raise ValueError('Frozen test images changed')
        print('Reusing frozen 11E manifest:',len(rows),'images',flush=True);return
    report=json.loads((ROOT/'outputs'/'advanced_report.json').read_text(encoding='utf8'))
    known=set(report['development_image_hashes']);found=dev_fingerprints(known)
    labels=np.load(ROOT/'models'/'replay_features.npz',allow_pickle=False)['labels'].tolist()
    assert set(ALIASES.values())<=set(labels)
    archive=DEST/'plantwild.zip';source_mode='full_sha256_verified'
    if a.full_download or archive.exists():
        with zipfile.ZipFile(download_full(archive)) as z:results=collect(z,known,found,labels)
    else:
        try:
            rz=RangeZip(URL);z=zipfile.ZipFile(rz)
        except (OSError,ValueError,zipfile.BadZipFile) as e:
            print('Partial download unavailable:',e,flush=True)
            with zipfile.ZipFile(download_full(archive)) as z:results=collect(z,known,found,labels)
        else:
            source_mode='pinned_revision_http_ranges_member_crc'
            with rz,z:results=collect(z,known,found,labels)
    rows,unknown,reject,by=results
    with manifest.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    counts=collections.Counter(r['label'] for r in rows)
    p={'source':'PlantWild v1 (ACM MM 2024)','source_url':URL,'archive_expected_sha256':EXPECTED,'source_mode':source_mode,'license':'CC BY-NC-ND 4.0; images remain unmodified','seed':SEED,'maximum_per_class':PER_CLASS,'sampling':'All v1 archive folders with exact compatible label; deterministic member order; no official split restriction because v1 never used for LeafVision classifier fitting; no model selection.','n':len(rows),'class_counts':dict(counts),'classes_present':len(counts),'crops_present':len({k.split('___')[0] for k in counts}),'missing_labels':sorted(set(labels)-set(counts)),'rejections':dict(reject),'unmapped_source_folders':dict(unknown),'development_exact_hashes':len(known),'development_perceptual_checked':len(found),'development_perceptual_missing':len(known)-len(found),'perceptual_rule':'dHash Hamming <=4 OR pHash Hamming <=5; approximate, not complete; test duplicates also filtered','manifest_sha256':hash_file(manifest),'limitations':['External CLASSIFIER comparison only. PlantWild related to PlantSeg used by segmenter, not a segmentation holdout.','Internet-sourced datasets may share near-duplicates or sources beyond these checks.','Source labels not independently reverified; healthy leaf reference labels are dataset labels, no individual clinical/agronomic confirmation.','Previous manual demo images not separately fingerprinted unless present in development hashes.','Only covered classes evaluated; no inference about uncovered classes.']}
    protocol.write_text(json.dumps(p,indent=2),encoding='utf8');print('Frozen test',len(rows),'images',len(counts),'classes',flush=True)
if __name__=='__main__':main()
