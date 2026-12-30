"""Download official PlantDoc cropped dataset and conservatively map compatible labels.
Original PlantDoc test is used for VALIDATION, not for final independent testing.
"""
import io,zipfile,urllib.request,hashlib,csv,json,collections
from pathlib import Path
from PIL import Image
import torch
URL='https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip'
MAPPING={
 'Apple Scab Leaf':'Apple___Apple_scab',
 'Apple leaf':'Apple___healthy',
 'Apple rust leaf':'Apple___Cedar_apple_rust',
 'Bell_pepper leaf spot':'Pepper,_bell___Bacterial_spot',
 'Bell_pepper leaf':'Pepper,_bell___healthy',
 'Blueberry leaf':'Blueberry___healthy',
 'Cherry leaf':'Cherry_(including_sour)___healthy',
 'Corn Gray leaf spot':'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
 'Corn leaf blight':'Corn_(maize)___Northern_Leaf_Blight',
 'Corn rust leaf':'Corn_(maize)___Common_rust_',
 'Peach leaf':'Peach___healthy',
 'Potato leaf early blight':'Potato___Early_blight',
 'Potato leaf late blight':'Potato___Late_blight',
 'Raspberry leaf':'Raspberry___healthy',
 'Soyabean leaf':'Soybean___healthy',
 'Squash Powdery mildew leaf':'Squash___Powdery_mildew',
 'Strawberry leaf':'Strawberry___healthy',
 'Tomato Early blight leaf':'Tomato___Early_blight',
 'Tomato Septoria leaf spot':'Tomato___Septoria_leaf_spot',
 'Tomato leaf bacterial spot':'Tomato___Bacterial_spot',
 'Tomato leaf late blight':'Tomato___Late_blight',
 'Tomato leaf mosaic virus':'Tomato___Tomato_mosaic_virus',
 'Tomato leaf yellow virus':'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
 'Tomato leaf':'Tomato___healthy',
 'Tomato mold leaf':'Tomato___Leaf_Mold',
 'Tomato two spotted spider mites leaf':'Tomato___Spider_mites Two-spotted_spider_mite',
 'grape leaf black rot':'Grape___Black_rot',
 'grape leaf':'Grape___healthy',
}
labels=set(torch.load('head38.pt',map_location='cpu',weights_only=True)['labels'])
missing={k:v for k,v in MAPPING.items() if v not in labels}
if missing:
 print('MAPPING MISMATCH. Fix mapping before proceeding:',missing)
 raise SystemExit(2)
print('Downloading official PlantDoc classification archive (may take time):',URL,flush=True)
req=urllib.request.Request(URL,headers={'User-Agent':'LeafVision-Academic-Research/1.0'})
with urllib.request.urlopen(req,timeout=180) as response:
 payload=response.read()
print('Archive bytes:',len(payload),'SHA256:',hashlib.sha256(payload).hexdigest(),flush=True)
z=zipfile.ZipFile(io.BytesIO(payload))
counts=collections.Counter();hashes={};rows=[];rejected=[]
for info in z.infolist():
 if info.is_dir():continue
 parts=Path(info.filename).parts
 if len(parts)<4 or parts[1] not in ('train','test'):continue
 source_class=parts[2]
 if source_class not in MAPPING:rejected.append(info.filename);continue
 if Path(info.filename).suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):continue
 label=MAPPING[source_class]; split='train' if parts[1]=='train' else 'val'
 data=z.read(info)
 try:
  with Image.open(io.BytesIO(data)) as im: im.verify()
 except Exception:rejected.append(info.filename);continue
 digest=hashlib.sha256(data).hexdigest()
 if digest in hashes:
  # never allow duplicates across splits, and skip within split as well
  rejected.append(info.filename);continue
 hashes[digest]=split
 dest=Path('data')/'plantdoc_official'/split/label/(digest[:16]+Path(info.filename).suffix.lower())
 dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
 rows.append([str(dest.resolve()),label,split,'PlantDoc-official-cropped']);counts[(split,label)]+=1
if not rows:raise RuntimeError('No mapped PlantDoc images were found. Check upstream archive structure.')
with open('manifest.csv','w',newline='',encoding='utf-8') as f:
 w=csv.writer(f);w.writerow(['path','label','split','source']);w.writerows(rows)
report={'dataset':'PlantDoc cropped','url':URL,'archive_sha256':hashlib.sha256(payload).hexdigest(),'license':'CC BY 4.0','mapped_classes':len({r[1] for r in rows}),'total_images':len(rows),'train':sum(r[2]=='train' for r in rows),'val':sum(r[2]=='val' for r in rows),'test':0,'unmapped_or_skipped':len(rejected),'class_counts':{f'{s}|{c}':n for (s,c),n in sorted(counts.items())},'notes':['PlantDoc labels are dataset-provided, not individually reverified by agronomist.','PlantDoc original test is validation for fine-tuning; no independent test set supplied.','Exact hash dedup only; perceptual duplicates and provenance overlap not excluded.','Only compatible subset of 38 classes is covered. Do not claim full 38-class adaptation.']}
Path('dataset_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='class_counts'},indent=2),flush=True)
print('Ready: manifest.csv. Review dataset_report.json before training.')
