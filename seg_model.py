import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU())
class LeafUNet(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__()
        weights=MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        self.encoder=mobilenet_v2(weights=weights).features[:18]
        self.decoder=nn.ModuleList([block(320+96,128),block(128+32,64),block(64+24,32),block(32+16,16)])
        self.head=nn.Conv2d(16,1,1)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def forward(self,rgb):
        x=(rgb-self.mean)/self.std
        skips=[]
        for i,layer in enumerate(self.encoder):
            x=layer(x)
            if i in (1,3,6,13):skips.append(x)
        for layer,s in zip(self.decoder,reversed(skips)):
            x=layer(torch.cat((F.interpolate(x,size=s.shape[-2:],mode='bilinear',align_corners=False),s),1))
        return F.interpolate(self.head(x),size=rgb.shape[-2:],mode='bilinear',align_corners=False)[:,0]
