import sys;sys.path.append('/workspace/work/tf')
import torch
from transformers import Dinov2Config,Dinov2Model
from ada.dino import Dino,MEAN,STD
torch.manual_seed(0);m=Dinov2Model(Dinov2Config(hidden_size=384,num_attention_heads=6,num_hidden_layers=12,image_size=518,patch_size=14)).eval()
with torch.no_grad():
    for p in m.parameters():p.add_(torch.randn_like(p)*.02)
s={k:v.numpy() for k,v in m.state_dict().items()};d=Dino(s);x=torch.rand(2,3,224,224)
with torch.no_grad():
    a=m(pixel_values=(x-torch.tensor(MEAN)[:,None,None])/torch.tensor(STD)[:,None,None]).last_hidden_state;c,p=d(x);b=torch.cat([c[:,None],p.flatten(1,2)],1)
print('size of numbers',a.abs().mean().item(),'biggest difference',(a-b).abs().max().item(),'names',len(s))
import time;x=torch.rand(32,3,224,224);t=time.time()
with torch.no_grad():d(x)
print('pictures per second',32/(time.time()-t))
