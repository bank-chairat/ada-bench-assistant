import torch,os
W='/workspace/work/';K=["resistor","potentiometer","capacitor","diode","LED","transistor","chip","inductor","fuse","switch","battery","buzzer","motor","board/module","breadboard","other"]
def low(p):return {k[6:]:v for k,v in torch.load(p,map_location='cpu',weights_only=True)['state'].items() if int(k.split('.')[1])<=10}
d=torch.load(W+'deep66.pt',weights_only=True);sm=torch.load(W+'small66.pt',weights_only=True);H=lambda v:v.half() if v.is_floating_point() else v
up={str(int(k.split('.')[1])+7)+k[4:]:H(v) for k,v in d.items() if k.startswith('up.')};head={k[7:]:v for k,v in d.items() if k.startswith('head.1.')}
os.makedirs('runs/p71',exist_ok=True);torch.save({'kinds':K,'l640':low('runs/p66/p66_640_state.pt'),'l960':low('runs/p66/p66_960_state.pt'),'deep':up,'head':head,**sm},'runs/p71/point.pt');print(os.path.getsize('runs/p71/point.pt')/1e6)
