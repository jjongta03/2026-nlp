"""Small supervised road-profile network; training/export only."""
import torch
from torch import nn

Y=[3.,4.,5.,6.,8.,10.,12.,16.,20.,26.,34.,45.,60.,80.]

class RoadNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[];cin=3
        for cout,k in [(24,5),(32,3),(64,3),(96,3),(128,3)]:
            layers.extend([nn.Conv2d(cin,cout,k,stride=2,padding=k//2,bias=False),nn.BatchNorm2d(cout),nn.SiLU()]);cin=cout
        self.features=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(128*3*5,256),nn.SiLU(),nn.Dropout(.1),nn.Linear(256,len(Y)*3+1))
        self.register_buffer('scale',torch.tensor(Y).add(3.))

    def forward(self,image):
        raw=self.head(self.features((image-.45)/.25));n=len(Y)
        x=raw[:,:n]*self.scale
        sigma=torch.nn.functional.softplus(raw[:,n:n*2])+.05
        visibility=torch.sigmoid(raw[:,n*2:n*3])
        width=4.3+.8*raw[:,n*3:]
        return torch.cat([x,sigma,visibility,width],dim=1)
