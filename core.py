from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models,transforms
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parent
MEAN=[.485,.456,.406]; STD=[.229,.224,.225]
CROP=transforms.Compose([transforms.Resize(182),transforms.CenterCrop(160)])
PREP=transforms.Compose([CROP,transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
AUG=transforms.Compose([transforms.Resize(192),transforms.RandomResizedCrop(160,scale=(.8,1.)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(15),transforms.ColorJitter(.2,.2,.15,.02),transforms.RandomApply([transforms.GaussianBlur(3)],p=.2),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
def head_checkpoint(path=ROOT/'head38.pt'):
    d=torch.load(path,map_location='cpu',weights_only=True)
    if len(d['labels'])!=38 or len(set(d['labels']))!=38 or d['crop']!=160 or d['resize']!=182:raise ValueError('Invalid 38-class checkpoint')
    return d
def load_model(path=ROOT/'head38.pt'):
    d=head_checkpoint(path)
    backbone=models.efficientnet_b0(weights=None if 'backbone' in d else models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    backbone.classifier=nn.Identity()
    if 'backbone' in d:
        if d.get('format')!='leafvision11d':raise ValueError('Unsupported full checkpoint format')
        backbone.load_state_dict(d['backbone'],strict=True)
    head=nn.Sequential(nn.Dropout(.25),nn.Linear(1280,38))
    head.load_state_dict(d['head'],strict=True)
    return backbone.eval(),head.eval(),d['labels']
def image_open(source):
    with Image.open(source) as im:
        if min(im.size)<64 or im.width*im.height>30_000_000:raise ValueError('Image must be 64 px minimum per side and at most 30 MP')
        return ImageOps.exif_transpose(im).convert('RGB')
def predict(model,img,multi=False):
    b,h,labels=model
    views=[img]
    if multi: views += [ImageOps.mirror(img),img.crop((int(img.width*.1),int(img.height*.1),int(img.width*.9),int(img.height*.9)))]
    with torch.inference_mode():p=h(b(torch.stack([PREP(v) for v in views]))).softmax(1).mean(0).numpy()
    return p
def gradcam(model,img,target=None):
    b,h,labels=model
    # Explicit feature extraction avoids stale hooks and preserves exact center crop.
    with torch.enable_grad():
        x=PREP(img).unsqueeze(0).requires_grad_(True)
        a=b.features(x)
        logits=h(b.avgpool(a).flatten(1))
        i=int(logits.argmax(1)) if target is None else int(target)
        g=torch.autograd.grad(logits[0,i],a)[0]
        cam=(g.mean((2,3),keepdim=True)*a).sum(1,keepdim=True).relu()
        cam=F.interpolate(cam,size=(160,160),mode='bilinear',align_corners=False)[0,0].detach().numpy()
    spread=float(cam.max()-cam.min())
    cam=(cam-cam.min())/spread if spread>1e-12 else np.zeros_like(cam)
    return np.asarray(CROP(img)),cam,i,spread>1e-12

@lru_cache(maxsize=1)
def _segmenter():
    from seg_model import LeafUNet
    seg=LeafUNet()
    seg.load_state_dict(torch.load(ROOT/'models/best_seg06b.pt',map_location='cpu',weights_only=True),strict=True)
    return seg.eval()

def segment(img):
    import cv2 as cv
    from lab import analyse
    rgb=np.asarray(img.resize((256,256)))
    _,leaf,suspect=analyse(rgb)
    seg=_segmenter()
    with torch.inference_mode(): lesion=seg(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float()/255).sigmoid()[0].numpy()>=.5
    overlay=rgb.copy()
    overlay[lesion]=(0.55*rgb[lesion]+0.45*np.array([255,110,40])).astype(np.uint8)
    cv.drawContours(overlay,cv.findContours(leaf.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,(0,220,235),2)
    return rgb,leaf,lesion,suspect,overlay
