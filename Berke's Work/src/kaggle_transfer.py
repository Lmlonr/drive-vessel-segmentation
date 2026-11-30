"""DRIVE experiment and inference demo. Run in a Kaggle notebook with the project input attached."""
import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision import models

NAMES = ['scratch', 'resnet18', 'mobilenet_v2', 'efficientnet_b0']
FILES = {'resnet18': 'resnet18-f37072fd.pth', 'mobilenet_v2': 'mobilenet_v2-b0353104.pth',
         'efficientnet_b0': 'efficientnet_b0_rwightman-7f5810bc.pth'}
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

def block(inc, out):
    return nn.Sequential(nn.Conv2d(inc, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(),
                         nn.Conv2d(out, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU())

class Segmenter(nn.Module):
    def __init__(self, name, weights=None):
        super().__init__()
        if name == 'scratch':
            widths = [16, 24, 32, 64, 128]
            stages = [nn.Sequential(nn.MaxPool2d(2), block(a,b)) for a,b in zip([3]+widths, widths)]
        else:
            base = getattr(models, name)(weights=None)
            if weights:
                base.load_state_dict(torch.load(weights / FILES[name], map_location='cpu', weights_only=True))
            if name == 'resnet18':
                widths = [64, 64, 128, 256, 512]
                stages = [nn.Sequential(base.conv1, base.bn1, base.relu),
                          nn.Sequential(base.maxpool, base.layer1), base.layer2, base.layer3, base.layer4]
            else:
                widths, ends = ([16,24,32,96,320], [2,4,7,14,18]) if name=='mobilenet_v2' else ([16,24,40,112,320], [2,3,4,6,8])
                stages = [base.features[a:b] for a,b in zip([0]+ends, ends)]
        self.encoder = nn.ModuleList(stages)
        self.decoder = nn.ModuleList()
        inc = widths[-1]
        for skip, out in zip(reversed(widths[:-1]), [64,48,32,24]):
            self.decoder.append(block(inc + skip, out))
            inc = out
        self.head = nn.Sequential(block(inc+3,16), nn.Conv2d(16,1,1))

    def forward(self, x):
        features = [x]
        for stage in self.encoder:
            features.append(stage(features[-1]))
        y = features.pop()
        for dec in self.decoder:
            skip = features.pop()
            y = F.interpolate(y, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            y = dec(torch.cat([y,skip],dim=1))
        y = F.interpolate(y, size=x.shape[-2:], mode='bilinear', align_corners=False)
        return self.head(torch.cat([y,x],dim=1))

def load_image(path, split):
    iid = path.stem.split('_')[0]
    folder = path.parent.parent
    rgb = np.array(Image.open(path).convert('RGB'))
    x = torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255
    f = torch.from_numpy(np.array(Image.open(folder/'mask'/f'{iid}_{split}_mask.gif').convert('L'))>0)[None]
    assert x.shape[1:]==f.shape[1:] and f.any()
    y = torch.zeros_like(f)
    if split=='training':
        y = torch.from_numpy(np.array(Image.open(folder/'1st_manual'/f'{iid}_manual1.gif').convert('L'))>0)[None]
        assert y.shape==f.shape and (y & f).any()
    return (x-MEAN)/STD, y.float(), f.float()

def loss(logits,y,f):
    bce = (F.binary_cross_entropy_with_logits(logits,y,reduction='none')*f).sum()/f.sum().clamp_min(1)
    p = logits.sigmoid()*f
    dims = (1,2,3)
    overlap = (2*(p*y).sum(dims)+1)/((p+y*f).sum(dims)+1)
    return bce+1-overlap.mean()

def measures(logits,y,f):
    p, y, f = logits>0, y.bool(), f.bool()
    tp,fp,fn = [(z&f).sum().item() for z in (p&y,p&~y,~p&y)]
    return dict(dice=2*tp/max(2*tp+fp+fn,1),iou=tp/max(tp+fp+fn,1),
                sensitivity=tp/max(tp+fn,1),precision=tp/max(tp+fp,1))

@torch.inference_mode()
def score(model, ids, data, device):
    model.eval()
    rows=[]
    for iid in ids:
        x,y,f = (a[None].to(device) for a in data[iid])
        logits=model(x)
        rows.append(dict(image=iid,loss=loss(logits,y,f).item(),**measures(logits,y,f)))
    return rows

def batch(ids,data,rng,device):
    samples=[]
    for _ in range(8):
        x,y,f=data[rng.choice(ids)]
        top=rng.randrange(x.shape[-2]-160+1)
        left=rng.randrange(x.shape[-1]-160+1)
        k=rng.randrange(4)
        flip=rng.randrange(2)
        parts=[]
        for a in (x,y,f):
            crop=a[:,top:top+160,left:left+160].rot90(k,(1,2))
            parts.append(crop.flip((2,)) if flip else crop)
        samples.append(parts)
    return tuple(torch.stack(v).to(device) for v in zip(*samples))

def save_json(path,obj):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj,indent=2))
    temporary.replace(path)

def fit(name,fold,train_ids,val_ids,test_ids,data,root,out,device):
    dest=out/f'{name}_fold{fold}'
    dest.mkdir(exist_ok=True)
    if (dest/'complete.json').is_file():
        return json.loads((dest/'complete.json').read_text())
    torch.manual_seed(100+fold)
    rng=random.Random(100+fold)
    model=Segmenter(name,root/'weights').to(device)
    curve=[]
    best=-1
    best_epoch=0
    stages=[('scratch',8,0.001)] if name=='scratch' else [('frozen',3,0.001),('fine_tuned',5,0.0003)]
    phase_peaks={}
    for phase,epochs,lr in stages:
        if phase=='fine_tuned':
            model.load_state_dict(torch.load(dest/'best.pt',weights_only=True,map_location=device))
        for i,stage in enumerate(model.encoder):
            stage.requires_grad_(phase=='scratch' or (phase=='fine_tuned' and i>=3))
        opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=lr)
        for _ in range(epochs):
            model.train()
            for stage in model.encoder:
                if not any(p.requires_grad for p in stage.parameters()):
                    stage.eval()
            values=[]
            for step in range(24):
                x,y,f=batch(train_ids,data,rng,device)
                opt.zero_grad(set_to_none=True)
                objective=loss(model(x),y,f)
                objective.backward()
                opt.step()
                values.append(float(objective.detach()))
            val=score(model,val_ids,data,device)
            vd=statistics.mean(v['dice'] for v in val)
            epoch=len(curve)+1
            curve.append(dict(model=name,fold=fold,epoch=epoch,stage=phase,train_loss=statistics.mean(values),
                              val_loss=statistics.mean(v['loss'] for v in val),val_dice=vd))
            phase_peaks[phase]=max(phase_peaks.get(phase,-1),vd)
            if vd>best:
                best,best_epoch=vd,epoch
                torch.save(model.state_dict(),dest/'best.tmp')
                (dest/'best.tmp').replace(dest/'best.pt')
            print(f'{name} fold {fold+1}/5 epoch {epoch}/8 {phase} val Dice {vd:.4f}',flush=True)
    model.load_state_dict(torch.load(dest/'best.pt',weights_only=True,map_location=device))
    test=score(model,test_ids,data,device)
    x=data[test_ids[0]][0][None].to(device)
    with torch.inference_mode():
        for _ in range(3):
            model(x)
        torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()
    item=dict(model=name,fold=fold,best_val=best,best_epoch=best_epoch,phase_peaks=phase_peaks,
              parameters=sum(p.numel() for p in model.parameters()),ms=(time.perf_counter()-start)*100,
              heldout=test,curve=curve,train=train_ids,validation=val_ids,evaluation=test_ids)
    save_json(dest/'complete.json',item)
    return item

@torch.inference_mode()
def predict_folder(name,checkpoint,input_dir,out,device):
    out.mkdir(parents=True,exist_ok=True)
    model=Segmenter(name).to(device)
    model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location=device))
    model.eval()
    files=sorted((input_dir/'images').glob('*.tif'))
    if not files:
        raise FileNotFoundError(f'No test images in {input_dir}')
    for path in files:
        x,_,f=load_image(path,'test')
        binary=(model(x[None].to(device))[0,0].cpu()>0)&f[0].bool()
        mask=binary.numpy()
        rgb=np.array(Image.open(path).convert('RGB'))
        rgb[mask]=(.45*rgb[mask]+.55*np.array([20,235,115])).astype('uint8')
        Image.fromarray(mask.astype('uint8')*255).save(out/f'{path.stem}_mask.png')
        Image.fromarray(rgb).save(out/f'{path.stem}_overlay.png')

def run(root,out):
    if not torch.cuda.is_available():
        raise RuntimeError('Enable the Kaggle GPU accelerator before running.')
    device=torch.device('cuda')
    print('Kaggle GPU:',torch.cuda.get_device_name(0),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((root/'folds.json').read_text())
    ids=meta['ids']
    folds=[[ids[i] for i in f] for f in meta['folds']]
    assert sorted(sum(folds,[]))==sorted(ids) and len(set(ids))==20
    data={i:load_image(root/'training'/'images'/f'{i}_training.tif','training') for i in ids}
    for file in FILES.values():
        assert hashlib.sha256((root/'weights'/file).read_bytes()).hexdigest().startswith(file.split('-')[-1].split('.')[0])
    runs=[]
    for fold,test_ids in enumerate(folds):
        val_ids=folds[(fold+1)%len(folds)]
        train_ids=sorted(set(ids)-set(test_ids)-set(val_ids))
        for name in NAMES:
            runs.append(fit(name,fold,train_ids,val_ids,test_ids,data,root,out,device))
    scores=pd.DataFrame([dict(model=r['model'],fold=r['fold'],**s) for r in runs for s in r['heldout']])
    scores.to_csv(out/'per_image.csv',index=False)
    curves=pd.DataFrame([e for r in runs for e in r['curve']])
    curves.to_csv(out/'training_curves.csv',index=False)
    summary=scores.groupby('model')[['dice','iou','sensitivity','precision']].mean()
    for name in NAMES:
        group=[r for r in runs if r['model']==name]
        summary.loc[name,'parameters']=group[0]['parameters']
        summary.loc[name,'forward_ms']=statistics.median(r['ms'] for r in group)
        for stage in group[0]['phase_peaks']:
            summary.loc[name,stage+'_val_dice']=statistics.mean(r['phase_peaks'][stage] for r in group)
    summary.to_csv(out/'summary.csv')
    fig,axes=plt.subplots(1,3,figsize=(13,3.6))
    for key,ax in zip(['train_loss','val_loss','val_dice'],axes):
        for name,group in curves.groupby('model'):
            group.groupby('epoch')[key].mean().plot(ax=ax,label=name)
        ax.set_title(key.replace('_',' ').title());ax.set_xlabel('Epoch');ax.grid(alpha=.25)
    axes[-1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'curves.png',dpi=150);plt.close(fig)
    # Predeclared deployment rule: select by validation only, using fold 0.
    chosen=max((r for r in runs if r['fold']==0),key=lambda r:r['best_val'])
    checkpoint=f"{chosen['model']}_fold0/best.pt"
    predict_folder(chosen['model'],out/checkpoint,root/'test',out/'demo',device)
    save_json(out/'run_summary.json',dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
              checkpoint=checkpoint,demo_model=chosen['model'],metrics=json.loads(summary.to_json(orient='index'))))
    print(summary.round(5).to_string(),flush=True)
    print('DRIVE_RUN_COMPLETE',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--out',type=Path,default=Path('/kaggle/working/drive_results'))
    parser.add_argument('--predict-with',type=Path)
    parser.add_argument('--model',choices=NAMES)
    args=parser.parse_args()
    if args.predict_with:
        if not args.model:
            parser.error('--model is required for inference')
        predict_folder(args.model,args.predict_with,args.root/'test',args.out,torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    else:
        run(args.root,args.out)
