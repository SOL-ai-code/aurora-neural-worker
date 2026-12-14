"""Experiment 016: pixel-prediction pretraining of visual memory, then neural QA.
No simulator action/identity/world-state labels go into gradient losses during pretraining.
Downstream receives only supervised question-answer target labels and example text.
Baselines: same architecture, same QA labels/updates, different visual initialization.

Note: all stories are synthetic and all QAs originate from an authored simulator.
"""
from __future__ import annotations
import argparse, copy, json, os, random, time, zlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F
import base_015 as b

ROOT=Path(__file__).resolve().parent
SEED=2026121316
H,W=b.H,b.W
DEVICE='cpu'
# One additional causal-explanation question per story. The answer is a short
# generated sentence grounded in the visually depicted action and world change.
EXTRA_QUESTIONS=['explain how the ball reached its final place ?', 'what caused the ball to arrive at its last location ?']
EXTRA_ALT='describe the events that brought the ball to where it ended up ?'
CAUSE_LABELS=[f'{how}_{person}_{loc}' for how in ('took','carried') for person in b.P for loc in b.LOC]+['cause_unobserved']
LABELS=b.ANS+CAUSE_LABELS
TOTAL_TASKS=b.NUM_TASKS+1
RESPONSE_STRINGS=b.RESPONSES + [
    (f'the ball arrived at the {loc} because {person} took it .' if how=='took' else
     f'the ball arrived at the {loc} because {person} moved while carrying it .')
    for how in ('took','carried') for person in b.P for loc in b.LOC] + ['i cannot tell how the ball arrived .']
VOC=b.VOC + sorted(set(b.TOK(' '.join(EXTRA_QUESTIONS+[EXTRA_ALT]+RESPONSE_STRINGS)))-set(b.VOC))
WI={v:i for i,v in enumerate(VOC)}
MAXQ=max(b.MAXQ,max(len(b.TOK(x)) for x in EXTRA_QUESTIONS+[EXTRA_ALT])+2)
MAXA=max(b.MAXA,max(len(b.TOK(x))+2 for x in RESPONSE_STRINGS))

def encode(text,n,bos=False):
 tok=(['<bos>']+b.TOK(text)+['<eos>']) if bos else b.TOK(text)
 return np.array(([WI.get(x,WI['<unk>']) for x in tok]+[0]*n)[:n],dtype=np.int64)

def decode(tokens):
 ans=[]
 for v in tokens:
  t=VOC[int(v)]
  if t in ('<eos>','<pad>'):break
  if t!='<bos>':ans.append(t)
 return ' '.join(ans).replace(' .','.').replace(' ?','?')

def qa_sequences(answers,tasks,alternate=False):
 q=np.zeros((len(tasks),MAXQ),np.int64);a=np.zeros((len(tasks),MAXA),np.int64)
 for i,t in enumerate(tasks):
  if int(t)==TOTAL_TASKS-1:
   question=EXTRA_ALT if alternate else EXTRA_QUESTIONS[i%2]
  else:question=b.ALT_QUESTIONS[int(t)] if alternate else b.QUESTIONS[int(t)][i%2]
  q[i]=encode(question,MAXQ);a[i]=encode(RESPONSE_STRINGS[int(answers[i,t])],MAXA,bos=True)
 return q,a

def causal_answer(events,hist):
  latest=None
  for j,(prev_hold,prev_places,hold,places) in enumerate(hist):
   if int(prev_places[prev_hold[0]]) != int(places[hold[0]]):
    verb,actor,_,_=events[j]
    latest=f'{"took" if verb==0 else "carried"}_{b.P[int(actor)]}_{b.LOC[int(places[hold[0]])]}'
  return len(b.ANS)+CAUSE_LABELS.index(latest if latest is not None else 'cause_unobserved')


def set_seed(seed=SEED):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)


def state_panel(holders, places):
 """Render observable world; do not expose holder/location integers to models."""
 im=Image.new('RGB',(W,H),(17,24,36));d=ImageDraw.Draw(im)
 xs=[9,24,39]; ys=[8,16,24]
 for i,x in enumerate(xs):
  d.line((x,1,x,H-2),fill=(39,52,63))
  b.location_icon(d,x,3,i)
 for who in range(3):
  x,y=xs[int(places[who])],ys[who]
  # Smaller icons avoid overlapping when three characters share a location.
  color=b.COLORS[who]
  if who==0:d.ellipse((x-3,y-3,x+3,y+3),fill=color)
  elif who==1:d.polygon([(x,y-4),(x-4,y+3),(x+4,y+3)],fill=color)
  else:d.rectangle((x-3,y-3,x+3,y+3),fill=color)
  if int(holders[0])==who:d.ellipse((x+3,y-5,x+6,y-2),fill=(250,209,67))
  if int(holders[1])==who:d.rectangle((x-6,y+2,x-3,y+5),fill=(189,117,245))
 return np.asarray(im,dtype=np.uint8).transpose(2,0,1).copy()


def story(idx, split, steps=16, paired=False):
 ev=b.event_sequence(idx,split,steps)
 if paired and idx%2:ev=ev[::-1].copy()
 ans,hist=b.state_and_answers(ev)
 ans=np.concatenate([ans,np.array([causal_answer(ev,hist)],dtype=np.int64)])
 actions=b.render_story(ev,split=split*100003+idx)
 before=np.stack([state_panel(st[0],st[1]) for st in hist])
 after=np.stack([state_panel(st[2],st[3]) for st in hist])
 return actions,before,after,ans,ev


def make_pretrain_data(worlds,split,steps=16):
 # states from simulator generate PICTURES, not privileged labels to the loss.
 arr=[[],[],[]]
 for i in range(worlds):
  a,s,n,_,_=story(i,split,steps)
  for v,x in enumerate([a,s,n]):arr[v].append(x)
 return tuple(np.concatenate(v,axis=0) for v in arr)


def make_story_data(worlds,split,steps=16):
 actions=[];states=[];answers=[];events=[]
 for i in range(worlds):
  a,_,n,y,e=story(i,split,steps)
  actions.append(a);states.append(n);answers.append(y);events.append(e)
 return (np.stack(actions),np.stack(states),np.stack(answers),np.stack(events))


class Encoder(nn.Module):
 def __init__(self,d=48):
  super().__init__()
  self.net=nn.Sequential(nn.Conv2d(3,12,5,2,2),nn.GELU(),nn.Conv2d(12,24,3,2,1),nn.GELU(),nn.Conv2d(24,24,3,2,1),nn.GELU(),nn.Flatten(),nn.Linear(24*4*6,d),nn.LayerNorm(d),nn.Tanh())
 def forward(self,x):return self.net(x.float()/255.)

class Perception(nn.Module):
 def __init__(self,dim=48):
  super().__init__();self.dim=dim
  self.action_encoder=Encoder(dim);self.state_encoder=Encoder(dim)
  self.transition=nn.Sequential(nn.Linear(dim*2,96),nn.GELU(),nn.Linear(96,dim),nn.Tanh())
  self.decoder=nn.Sequential(nn.Linear(dim,24*4*6),nn.GELU(),nn.Unflatten(1,(24,4,6)),
    nn.ConvTranspose2d(24,24,4,2,1),nn.GELU(),
    nn.ConvTranspose2d(24,12,4,2,1),nn.GELU(),nn.ConvTranspose2d(12,3,4,2,1),nn.Sigmoid())
 def latent(self,actions,states):
  if actions.ndim==5:
   z1=self.action_encoder(actions.reshape(-1,3,H,W));z2=self.state_encoder(states.reshape(-1,3,H,W))
   return torch.cat([z1,z2],1).reshape(len(actions),actions.shape[1],-1)
  return torch.cat([self.action_encoder(actions),self.state_encoder(states)],dim=1)
 def forward_pretrain(self,actions,before,after):
  zact=self.action_encoder(actions);zbefore=self.state_encoder(before);zafter=self.state_encoder(after)
  pred=self.transition(torch.cat([zbefore,zact],-1))
  return self.decoder(pred),self.decoder(zafter),self.decoder(zbefore),zafter,pred


def pixel_loss(pred,target,weight=None):
 if weight is None:return F.mse_loss(pred,target)
 return ((pred-target).square()*weight).sum()/weight.sum()/3


def eval_prediction(m,images,batch=180):
 m.eval();tot=0;totcopy=0;change=0;changescopy=0;count=0
 with torch.no_grad():
  for j in range(0,len(images[0]),batch):
   a,s,n=[torch.from_numpy(z[j:j+batch]) for z in images]
   p,*_=m.forward_pretrain(a,s,n)
   target=n.float()/255.;prior=s.float()/255.
   sq=(p-target).square();base=(prior-target).square()
   mask=(target-prior).abs().amax(1,keepdim=True)>.13
   x=mask.expand_as(sq);tot+=sq.sum().item();totcopy+=base.sum().item();count+=sq.numel()
   change+=sq[x].sum().item();changescopy+=base[x].sum().item()
 return {'pixel_mse':tot/count,'copy_previous_pixel_mse':totcopy/count,'changed_pixel_mse':change/max(1,images_changed_count(images)),
  'copy_previous_changed_mse':changescopy/max(1,images_changed_count(images))}


def images_changed_count(images):
 s,n=images[1:];return int(np.count_nonzero(np.broadcast_to((np.abs(n.astype(np.int16)-s.astype(np.int16)).max(1,keepdims=True)>33),n.shape)))


def pretrain_visual(m,train,val,steps=260,batch=96):
 m.train();rng=np.random.default_rng(SEED+4);opt=torch.optim.AdamW(m.parameters(),lr=.002)
 log=[];t0=time.time();n=len(train[0])
 for st in range(steps):
  inds=rng.integers(0,n,batch)
  a,s,z=[torch.from_numpy(x[inds]) for x in train]
  pred,recon,prev,zt,zpred=m.forward_pretrain(a,s,z)
  after=z.float()/255.;before=s.float()/255.
  mask=(after-before).abs().amax(1,keepdim=True)>.13
  wt=1.+5.*mask.float()
  # self-supervised from pixels: predict next visible world, reconstruct current and future images.
  loss=pixel_loss(pred,after,wt)+.35*pixel_loss(recon,after,wt)+.15*pixel_loss(prev,before)
  opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
  if (st+1)%40==0 or st==steps-1:
   r={'step':st+1,'train_loss':round(float(loss.item()),5),'elapsed_s':round(time.time()-t0,1)}
   log.append(r);print('PRETRAIN',json.dumps(r),flush=True)
 torch.save({'model':m.state_dict(),'steps':steps},ROOT/'pixel_predictor_016.pt')
 metrics=eval_prediction(m,val)
 print('PIXEL_EVAL',json.dumps(metrics),flush=True)
 return log,metrics


class QA(nn.Module):
 def __init__(self,dim=48,h=96):
  super().__init__();self.visual=Perception(dim)
  self.mem=nn.Linear(dim*2,h)
  self.word=nn.Embedding(len(VOC),48,padding_idx=0)
  self.qgru=nn.GRU(48,h,batch_first=True)
  self.temporal=nn.GRU(h,h,batch_first=True)
  self.cross=nn.MultiheadAttention(h,4,batch_first=True)
  self.fuse=nn.Sequential(nn.Linear(h*3,h),nn.GELU(),nn.LayerNorm(h))
  self.head=nn.Linear(h,len(LABELS))
  self.init=nn.Linear(h,h)
  self.decoder=nn.GRU(48,h,batch_first=True)
  self.out=nn.Linear(h,len(VOC))
 def core(self,features,questions,mode='normal'):
  if mode=='blank':features=torch.zeros_like(features)
  elif mode=='reverse':features=features.flip(1)
  elif mode=='bag':features=features.mean(1,keepdim=True).expand_as(features)
  elif mode=='last':features=torch.cat([torch.zeros_like(features[:,:-1]),features[:,-1:]],1)
  elif mode=='no_action':features=torch.cat([torch.zeros_like(features[:,:,:features.shape[-1]//2]),features[:,:,features.shape[-1]//2:]],-1)
  elif mode=='no_state':features=torch.cat([features[:,:,:features.shape[-1]//2],torch.zeros_like(features[:,:,features.shape[-1]//2:])],-1)
  hs,_=self.temporal(self.mem(features))
  lens=questions.ne(0).sum(1).clamp(min=1).cpu()
  packed=nn.utils.rnn.pack_padded_sequence(self.word(questions),lens,batch_first=True,enforce_sorted=False)
  _,qh=self.qgru(packed);q=qh[-1]
  ctx,_=self.cross(q[:,None,:],hs,hs,need_weights=False)
  rep=self.fuse(torch.cat([q,ctx[:,0,:],hs[:,-1,:]],-1))
  return self.head(rep),rep
 def forward(self,features,question,response=None,mode='normal'):
  label,rep=self.core(features,question,mode)
  if response is None:return label,None
  init=torch.tanh(self.init(rep))[None]
  seq,_=self.decoder(self.word(response[:,:-1]),init)
  return label,self.out(seq)
 @torch.no_grad()
 def speak(self,features,question,mode='normal'):
  self.eval();scores,rep=self.core(features,question,mode)
  h=torch.tanh(self.init(rep))[None];prev=torch.full((len(rep),1),WI['<bos>'],dtype=torch.long)
  out=[]
  for i in range(MAXA-1):
   s,h=self.decoder(self.word(prev),h)
   prev=self.out(s).argmax(-1)
   out.append(prev[:,0])
  return scores.argmax(-1),torch.stack(out,1)


@torch.no_grad()
def cache_latents(model,stories,batch=70):
 model.eval();a,s=stories[:2];codes=[]
 for i in range(0,len(a),batch):
  q=model.visual.latent(torch.from_numpy(a[i:i+batch]),torch.from_numpy(s[i:i+batch]))
  codes.append(q.numpy().astype(np.float16))
 return np.concatenate(codes)

@torch.no_grad()
def all_tasks(model,code,answers,mode='normal',alt=False,batch=160,gen=False):
 model.eval();total=0;hits=0;per={};sent=0;n_sent=0;ex=[]
 for task in range(TOTAL_TASKS):
  ok=0
  for j in range(0,len(code),batch):
   idx=slice(j,min(j+batch,len(code)))
   tasks=np.full(len(code[idx]),task,dtype=np.int64)
   qq,aa=qa_sequences(answers[idx],tasks,alternate=alt)
   x=torch.from_numpy(code[idx].astype(np.float32));q=torch.from_numpy(qq)
   if gen and task<6 and j<batch:
    pred,speech=model.speak(x,q,mode)
    n=min(12,len(speech));expected=[decode(t[1:]) for t in aa[:n]];actual=[decode(t) for t in speech[:n].numpy()]
    sent+=sum(u==v for u,v in zip(actual,expected));n_sent+=n
   else:
    logits,_=model.core(x,q,mode);pred=logits.argmax(-1)
   correct=(pred.numpy()==answers[idx,task]);ok+=int(correct.sum())
   if j==0 and task<3:
    for k in range(min(3,len(pred))):ex.append({'question':(EXTRA_ALT if alt else EXTRA_QUESTIONS[0]) if task==TOTAL_TASKS-1 else (b.ALT_QUESTIONS[task] if alt else b.QUESTIONS[task][0]),
       'expected':LABELS[int(answers[j+k,task])],'predicted':LABELS[int(pred[k])]})
  per[str(task)]={'accuracy':ok/len(code),'hits':ok,'n':len(code)};total+=len(code);hits+=ok
 return {'accuracy':hits/total,'hits':hits,'n':total,'per_task':per,'examples':ex,'sample_sentence_accuracy':sent/n_sent if n_sent else None,'sample_sentence_n':n_sent}


def train_qa(model,train,val,epochs=7,updates_per_epoch=65,bs=88,seed=0,lr=.002,joint_steps=24):
 """Fair two-phase comparison: cached/frozen perception then equally budgeted joint updates."""
 set_seed(SEED+seed)
 # Freeze the visual encoders so QA learns to READ saved experiences efficiently.
 # The small final joint phase updates both perception and language using QA loss only.
 for p in model.visual.parameters():p.requires_grad_(False)
 train_z=cache_latents(model,train)
 val_z=cache_latents(model,val)
 optim=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=lr)
 rng=np.random.default_rng(SEED+23);best=-1;curve=[]
 target_path=ROOT/f'qa_{"pretrained" if seed==11 else "scratch"}_016.pt'
 def record(ep,loss,phase,elapsed,encoded_val):
  nonlocal best
  val_res=all_tasks(model,encoded_val,val[2]);acc=val_res['accuracy']
  rec={'epoch':ep,'phase':phase,'train_loss':round(float(loss),4),'val_accuracy':round(acc,4),'seconds':round(float(elapsed),1)}
  curve.append(rec);print('QA',seed,json.dumps(rec),flush=True)
  if acc>best:
   best=acc;torch.save({'model':model.state_dict(),'epoch':ep,'phase':phase,'seed':seed,'val_accuracy':acc},target_path)
 for ep in range(epochs):
  model.train();st=time.time();loss_total=0
  for _ in range(updates_per_epoch):
   rows=rng.integers(0,len(train_z),size=bs)
   task=rng.integers(0,TOTAL_TASKS,size=bs)
   qq,resp=qa_sequences(train[2][rows],task)
   feats=torch.from_numpy(train_z[rows].astype(np.float32))
   labels=torch.from_numpy(train[2][rows,task])
   pred,seq=model(feats,torch.from_numpy(qq),torch.from_numpy(resp))
   loss=F.cross_entropy(pred,labels)+.35*F.cross_entropy(seq.reshape(-1,len(VOC)),torch.from_numpy(resp[:,1:]).reshape(-1),ignore_index=0)
   optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);optim.step();loss_total+=loss.item()
  record(ep+1,loss_total/updates_per_epoch,'cached',time.time()-st,val_z)
 # Late, explicitly measured end-to-end visual fine-tune, same schedule for both models.
 checkpoint=torch.load(target_path,weights_only=False,map_location='cpu');model.load_state_dict(checkpoint['model'])
 for p in model.visual.parameters():p.requires_grad_(True)
 opt_joint=torch.optim.AdamW(model.parameters(),lr=.0008)
 st=time.time();loss_total=0
 for i in range(joint_steps):
  rows=rng.integers(0,len(train[0]),size=bs)
  tasks=rng.integers(0,TOTAL_TASKS,size=bs)
  qq,resp=qa_sequences(train[2][rows],tasks)
  feat=model.visual.latent(torch.from_numpy(train[0][rows]),torch.from_numpy(train[1][rows]))
  pred,seq=model(feat,torch.from_numpy(qq),torch.from_numpy(resp))
  loss=F.cross_entropy(pred,torch.from_numpy(train[2][rows,tasks]))+.35*F.cross_entropy(seq.reshape(-1,len(VOC)),torch.from_numpy(resp[:,1:]).reshape(-1),ignore_index=0)
  opt_joint.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt_joint.step();loss_total+=loss.item()
 record(epochs+1,loss_total/max(1,joint_steps),'joint',time.time()-st,cache_latents(model,val))
 ck=torch.load(target_path,weights_only=False,map_location='cpu');model.load_state_dict(ck['model'])
 return curve


def plots(pretrain_logs,curves):
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(8,4.6));
 for label,cv in curves.items():ax.plot([r['epoch'] for r in cv],[100*r['val_accuracy'] for r in cv],marker='o',label=label)
 ax.set(xlabel='Supervised QA epoch',ylabel='Exact answer accuracy (%)',title='Does visual next-frame pretraining help language learning?')
 ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(ROOT/'learning_comparison_016.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,4));ax.plot([z['step'] for z in pretrain_logs],[z['train_loss'] for z in pretrain_logs],marker='o')
 ax.set(title='Pixel-only next-state prediction training',xlabel='Unlabeled updates',ylabel='Weighted pixel loss');ax.grid(alpha=.25);fig.tight_layout();fig.savefig(ROOT/'visual_pretraining_016.png',dpi=160);plt.close(fig)


def gallery():
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 aa,bb,cc,_,_=story(45,split=22)
 fig,ax=plt.subplots(4,3,figsize=(8.5,7.6));
 for i,event_id in enumerate([0,4,9,15]):
  for col,x in enumerate((bb[event_id],aa[event_id],cc[event_id])):
   ax[i,col].imshow(x.transpose(1,2,0));ax[i,col].axis('off');
   if i==0:ax[i,col].set_title(['Before (image)','Observed action','After (image)'][col])
  ax[i,0].set_ylabel(f'Event {event_id+1}')
 fig.suptitle('Pixel-only prediction training examples (no state labels supplied)',y=.997,fontsize=11);fig.tight_layout();fig.savefig(ROOT/'visual_world_016.png',dpi=170);plt.close(fig)


def run(opts):
 set_seed();t0=time.time();print('GENERATE PIXEL EXPERIENCES',flush=True)
 px=Perception()
 if opts.reuse_visual:
  ck=torch.load(ROOT/'pixel_predictor_016.pt',weights_only=False,map_location='cpu')
  assert ck['steps']==opts.prediction_steps
  px.load_state_dict(ck['model'])
  val_px=make_pretrain_data(160,1)
  dynamics=eval_prediction(px,val_px)
  pt_curve=[]
  logfile=ROOT/'pretraining_016.log'
  if logfile.exists():
   for line in logfile.read_text().splitlines():
    if line.startswith('PRETRAIN '):pt_curve.append(json.loads(line[9:]))
  print('REUSED_FROZEN_PIXEL_PREDICTOR',json.dumps(dynamics),flush=True)
 else:
  train_px=make_pretrain_data(opts.pretrain_worlds,0)
  val_px=make_pretrain_data(160,1)
  print('UNLABELED',len(train_px[0]),'transitions',flush=True)
  pt_curve,dynamics=pretrain_visual(px,train_px,val_px,steps=opts.prediction_steps,batch=opts.prediction_batch)
  del train_px
 del val_px
 print('GENERATE QUESTION SUPERVISION',flush=True)
 train=make_story_data(opts.train_stories,10)
 val=make_story_data(opts.val_stories,11)
 test=make_story_data(opts.test_stories,12)
 print('QA_STORIES',len(train[0]),len(val[0]),len(test[0]),flush=True)
 init=QA();init_state=copy.deepcopy(init.state_dict())
 # Both start with the exact same fresh QA parameters; only pretrained visual initialization differs.
 scratch=QA();scratch.load_state_dict(init_state)
 pretrained=QA();pretrained.load_state_dict(init_state)
 pretrained.visual.load_state_dict(px.state_dict())
 print('RUN SCRATCH CONTROL',flush=True)
 cs=train_qa(scratch,train,val,epochs=opts.epochs,updates_per_epoch=opts.qa_steps,bs=opts.qa_batch,seed=12,joint_steps=opts.joint_steps)
 print('RUN VISUALLY PRETRAINED',flush=True)
 cp=train_qa(pretrained,train,val,epochs=opts.epochs,updates_per_epoch=opts.qa_steps,bs=opts.qa_batch,seed=11,joint_steps=opts.joint_steps)
 print('BLIND TEST',flush=True)
 results={}
 for label,model in [('scratch',scratch),('visual_pretrained',pretrained)]:
  z=cache_latents(model,test)
  r={mode:all_tasks(model,z,test[2],mode=mode,gen=(mode=='normal')) for mode in ('normal','blank','bag','reverse','no_action','no_state')}
  r['alt_wording']=all_tasks(model,z,test[2],alt=True)
  print('SCORE',label,json.dumps({k:round(v['accuracy'],4) for k,v in r.items()}),flush=True)
  # More robust speech evaluation across more question types and frames.
  results[label]=r
  if label=='visual_pretrained':
   np.savez_compressed(ROOT/'heldout_visual_memories_016.npz',codes=z.astype(np.float16),answers=test[2])
   results['memory_storage']={'int8_code_bytes':int(z.shape[1]*z.shape[2]*len(z)),
    'float16_code_bytes':int(z.nbytes),'raw_rgb_bytes':int(test[0].nbytes+test[1].nbytes),
    'raw_rgb_zlib_bytes':len(zlib.compress(test[0].tobytes()+test[1].tobytes(),6)),
    'float16_codes_zlib_bytes':len(zlib.compress(z.tobytes(),6))}
 results['pixel_only_pretraining']={'unlabeled_transitions':opts.pretrain_worlds*16,'updates':opts.prediction_steps,'validation':dynamics}
 results['qa_training']={'train_stories':len(train[0]),'valid_stories':len(val[0]),'blind_stories':len(test[0]),'supervised_updates_each':opts.epochs*opts.qa_steps+opts.joint_steps,'cached_code_updates_each':opts.epochs*opts.qa_steps,'joint_visual_updates_each':opts.joint_steps,'batch_size':opts.qa_batch,
  'architecture_same':True,'extra_hidden_state_training_targets':False}
 results['parameters']={'perception':sum(p.numel() for p in px.parameters()),'qa':sum(p.numel() for p in pretrained.parameters())}
 results['model_bytes']={'pretrained':(ROOT/'qa_pretrained_016.pt').stat().st_size,'scratch':(ROOT/'qa_scratch_016.pt').stat().st_size,'visual_predictor':(ROOT/'pixel_predictor_016.pt').stat().st_size}
 results['runtime_seconds']=round(time.time()-t0,1)
 (ROOT/'results_016.json').write_text(json.dumps(results,indent=2))
 (ROOT/'curves_016.json').write_text(json.dumps({'self_supervised':pt_curve,'qa_pretrained':cp,'qa_scratch':cs},indent=2))
 plots(pt_curve,{'With pixel pretraining':cp,'Scratch':cs});gallery()
 print('COMPLETE',json.dumps({'pretrained':results['visual_pretrained']['normal']['accuracy'],'scratch':results['scratch']['normal']['accuracy'],'runtime_seconds':results['runtime_seconds']}),flush=True)
 return results

if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--pretrain-worlds',type=int,default=850);ap.add_argument('--prediction-steps',type=int,default=240);ap.add_argument('--prediction-batch',type=int,default=96)
 ap.add_argument('--train-stories',type=int,default=1800);ap.add_argument('--val-stories',type=int,default=300);ap.add_argument('--test-stories',type=int,default=500)
 ap.add_argument('--epochs',type=int,default=7);ap.add_argument('--qa-steps',type=int,default=65);ap.add_argument('--qa-batch',type=int,default=88)
 ap.add_argument('--joint-steps',type=int,default=24);ap.add_argument('--reuse-visual',action='store_true')
 opts=ap.parse_args();run(opts)