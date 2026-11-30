"""Matched Keras/TensorFlow and PyTorch CNN experiment on Kaggle."""
import os
os.environ['KERAS_BACKEND']='tensorflow'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import argparse, gc, json, random, statistics, sys, time, zipfile, platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import torch
from torch import nn
from torchvision.models.resnet import BasicBlock
from torchvision.models.mobilenetv2 import InvertedResidual
from torchvision.models.efficientnet import MBConv
from torchvision.ops import SqueezeExcitation
from PIL import Image

parser=argparse.ArgumentParser()
parser.add_argument('--input-script',type=Path,required=True)
parser.add_argument('--reference',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
sys.path.insert(0,str(args.input_script.parent))
import kaggle_transfer as ref
root=args.input_script.parent
out=args.out; out.mkdir(exist_ok=True,parents=True)
gpus=tf.config.list_physical_devices('GPU')
if not gpus: raise RuntimeError('TensorFlow cannot see a Kaggle GPU')
tf.config.set_visible_devices(gpus[0],'GPU')
tf.config.experimental.set_memory_growth(gpus[0],True)
torch.set_num_threads(2)
print('KERAS_GPU',tf.config.experimental.get_device_details(gpus[0]),flush=True)

@keras.utils.register_keras_serializable(package='DRIVE')
class ResizeLike(layers.Layer):
    def call(self, inputs):
        x,skip=inputs
        return tf.image.resize(x,tf.shape(skip)[1:3],method='bilinear')
    def compute_output_shape(self, shapes):
        return (shapes[0][0],shapes[1][1],shapes[1][2],shapes[0][-1])

@keras.utils.register_keras_serializable(package='DRIVE')
class StageDropout(layers.Dropout):
    def call(self,x,training=False):
        return super().call(x,training=training if self.trainable else False)

def arr(t): return t.detach().cpu().numpy()

def apply_module(m,x):
    if isinstance(m,nn.Sequential):
        for op in m: x=apply_module(op,x)
        return x
    if isinstance(m,nn.Conv2d):
        if any(m.padding): x=layers.ZeroPadding2D(m.padding)(x)
        settings=dict(kernel_size=m.kernel_size,strides=m.stride,padding='valid',use_bias=m.bias is not None)
        if m.groups==m.in_channels and m.in_channels>1:
            assert m.out_channels==m.in_channels
            layer=layers.DepthwiseConv2D(**settings)
            weight=arr(m.weight).transpose(2,3,0,1)
        else:
            assert m.groups==1
            layer=layers.Conv2D(m.out_channels,**settings)
            weight=arr(m.weight).transpose(2,3,1,0)
        y=layer(x); layer.set_weights([weight]+([arr(m.bias)] if m.bias is not None else [])); return y
    if isinstance(m,nn.BatchNorm2d):
        bn=layers.BatchNormalization(epsilon=m.eps,momentum=1-m.momentum)
        y=bn(x); bn.set_weights([arr(t) for t in (m.weight,m.bias,m.running_mean,m.running_var)]);return y
    if isinstance(m,nn.ReLU6): return layers.ReLU(max_value=6.0)(x)
    if isinstance(m,nn.ReLU): return layers.ReLU()(x)
    if isinstance(m,nn.SiLU): return layers.Activation('swish')(x)
    if isinstance(m,nn.Sigmoid): return layers.Activation('sigmoid')(x)
    if isinstance(m,nn.Identity): return x
    if isinstance(m,nn.MaxPool2d):
        if m.padding: x=layers.ZeroPadding2D(m.padding)(x)
        return layers.MaxPooling2D(m.kernel_size,strides=m.stride,padding='valid')(x)
    if isinstance(m,BasicBlock):
        y=apply_module(m.relu,apply_module(m.bn1,apply_module(m.conv1,x)))
        y=apply_module(m.bn2,apply_module(m.conv2,y))
        skip=apply_module(m.downsample,x) if m.downsample is not None else x
        return layers.ReLU()(layers.Add()([skip,y]))
    if isinstance(m,InvertedResidual):
        y=apply_module(m.conv,x); return layers.Add()([x,y]) if m.use_res_connect else y
    if isinstance(m,MBConv):
        y=apply_module(m.block,x)
        if m.use_res_connect:
            y=StageDropout(m.stochastic_depth.p,noise_shape=(None,1,1,1))(y)
            y=layers.Add()([x,y])
        return y
    if isinstance(m,SqueezeExcitation):
        y=layers.GlobalAveragePooling2D(keepdims=True)(x)
        y=apply_module(m.activation,apply_module(m.fc1,y))
        y=apply_module(m.scale_activation,apply_module(m.fc2,y))
        return layers.Multiply()([x,y])
    raise TypeError(type(m))

def make_model(src):
    image=keras.Input(shape=(None,None,3),name='rgb')
    x=image; features=[]; stages=[]
    for i,m in enumerate(src.encoder):
        s=keras.Input(shape=(None,None,int(x.shape[-1])))
        enc=keras.Model(s,apply_module(m,s),name=f'encoder_stage_{i}')
        stages.append(enc); x=enc(x);features.append(x)
    for skip,block in zip(reversed(features[:-1]),src.decoder):
        x=ResizeLike()([x,skip]);x=apply_module(block,layers.Concatenate()([x,skip]))
    x=ResizeLike()([x,image]);x=apply_module(src.head,layers.Concatenate()([x,image]))
    return keras.Model(image,x),stages

@keras.utils.register_keras_serializable(package='DRIVE')
def masked_loss(target,logits):
    y,f=target[...,0:1],target[...,1:2]
    ce=tf.nn.sigmoid_cross_entropy_with_logits(labels=y,logits=logits)
    p=tf.sigmoid(logits)*f
    a=[1,2,3]; dice=(2*tf.reduce_sum(p*y,a)+1)/(tf.reduce_sum(p+y*f,a)+1)
    return tf.reduce_sum(ce*f)/tf.maximum(tf.reduce_sum(f),1.) + 1.-tf.reduce_mean(dice)

def nhwc(t): return t.permute(0,2,3,1).numpy()
def metrics(logits,y,f):
    p=(logits>0)[f];t=y[f];tp=np.sum(p&t);fp=np.sum(p&~t);fn=np.sum(~p&t)
    return dict(dice=float(2*tp/max(1,2*tp+fp+fn)),iou=float(tp/max(1,tp+fp+fn)),accuracy=float(np.mean(p==t)))

def evaluate(net,ids,data,is_keras):
    rows=[]
    for iid in ids:
        x,y,f=data[iid]
        if is_keras:
            z=net(nhwc(x[None]),training=False).numpy()[0,:,:,0]
        else:
            with torch.inference_mode(): z=net(x[None]).numpy()[0,0]
        rows.append(dict(image=iid,**metrics(z,y.numpy()[0]>0,f.numpy()[0]>0)))
    return rows

def fit_one(name,fold,data):
    dest=out/f'{name}_fold{fold}'; dest.mkdir(exist_ok=True)
    done=dest/'complete.json'
    if done.exists(): return json.loads(done.read_text())
    meta=json.loads((args.reference/dest.name/'complete.json').read_text())
    print('KERAS_FIT_START',name,fold+1,flush=True)
    keras.backend.clear_session();gc.collect();keras.utils.set_random_seed(100+fold);torch.manual_seed(100+fold)
    rng=random.Random(100+fold)
    src=ref.Segmenter(name,root/'weights').eval()
    net,stages=make_model(src)
    probe=data[meta['train'][0]][0][None,:,112:272,120:280].contiguous()
    with torch.inference_mode(): before=src(probe).numpy()[0,0]
    err=float(np.max(np.abs(before-net(nhwc(probe),training=False).numpy()[0,:,:,0])))
    if not np.isfinite(err) or err>0.015: raise ValueError(f'Initial CNN parity failed: {err}')
    src.load_state_dict(torch.load(args.reference/dest.name/'best.pt',weights_only=True,map_location='cpu'))
    reference=evaluate(src,meta['evaluation'],data,False);del src
    for a,b in zip(reference,meta['heldout']):
        if a['image']!=b['image'] or abs(a['dice']-b['dice'])>0.0008: raise ValueError('Saved PyTorch checkpoint does not match archived Dice')
    best=-1; history=[]; phase_best={}; epoch=0
    schedule=[('scratch',8,.001)] if name=='scratch' else [('frozen',3,.001),('fine_tuned',5,.0003)]
    for phase,epochs,lr in schedule:
        if phase=='fine_tuned': net.load_weights(dest/'best.weights.h5')
        for i,stage in enumerate(stages): stage.trainable=phase=='scratch' or (phase=='fine_tuned' and i>=3)
        net.compile(optimizer=keras.optimizers.Adam(learning_rate=lr,epsilon=1e-8),loss=masked_loss,jit_compile=False)
        for _ in range(epochs):
            epoch+=1;net.reset_metrics()
            for step in range(24):
                x,y,f=ref.batch(meta['train'],data,rng,'cpu')
                train_loss=float(net.train_on_batch(nhwc(x),nhwc(torch.cat((y,f),1))))
            vals=evaluate(net,meta['validation'],data,True); vd=statistics.mean(r['dice'] for r in vals)
            history.append(dict(epoch=epoch,stage=phase,train_loss=train_loss,validation_dice=vd))
            phase_best[phase]=max(vd,phase_best.get(phase,-1))
            if vd>best:
                best=vd; best_epoch=epoch;net.save_weights(dest/'best.weights.h5')
            print(f'KERAS_EPOCH {name} fold {fold+1}/5 epoch {epoch}/8 {phase} val Dice {vd:.4f}',flush=True)
    net.load_weights(dest/'best.weights.h5');held=evaluate(net,meta['evaluation'],data,True)
    rec=dict(model=name,fold=fold,best_val=best,best_epoch=best_epoch,phases=phase_best,initial_parity_error=err,history=history,keras=held,pytorch=reference)
    ref.save_json(done,rec); return rec

meta=json.loads((root/'folds.json').read_text());data={i:ref.load_image(root/'training'/'images'/f'{i}_training.tif','training') for i in meta['ids']}
runs=[fit_one(n,k,data) for k in range(5) for n in ref.NAMES]
per=pd.DataFrame([dict(model=r['model'],fold=r['fold'],framework=f,**v) for r in runs for f in ('keras','pytorch') for v in r[f]])
per.to_csv(out/'per_image.csv',index=False)
summary=per.groupby(['model','framework'])[['accuracy','dice','iou']].mean();summary.to_csv(out/'comparison.csv'); print(summary.round(6).to_string(),flush=True)
curves=pd.DataFrame([dict(model=r['model'],fold=r['fold'],**v) for r in runs for v in r['history']]);curves.to_csv(out/'training_curves.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(10,3.2));
for name,g in curves.groupby('model'):
    for k,ax in zip(['train_loss','validation_dice'],axes):g.groupby('epoch')[k].mean().plot(ax=ax,label=name);ax.set_title(k.replace('_',' ').title());ax.set_xlabel('Epoch')
axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'keras_curves.png',dpi=150);plt.close(fig)
selected=max((r for r in runs if r['fold']==0),key=lambda r:r['best_val']); cp=out/(selected['model']+'_fold0')/'best.weights.h5'
ref.save_json(out/'environment.json',dict(python=platform.python_version(),keras=keras.__version__,tensorflow=tf.__version__,gpu=tf.config.experimental.get_device_details(gpus[0])['device_name'],demo_checkpoint=str(cp.relative_to(out))))
package=Path('/kaggle/working/drive_keras_results.zip')
with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
    z.write(__file__,'keras_comparison.py')
    for path in out.rglob('*'):
        if path.is_file() and (not path.name.endswith('.h5') or path==cp):z.write(path,str(path.relative_to(out)))
import hashlib
print('KERAS_ARCHIVE_SHA256',hashlib.sha256(package.read_bytes()).hexdigest(),flush=True)
print('KERAS_COMPARE_COMPLETE',len(per),'paired-framework image rows',flush=True)
