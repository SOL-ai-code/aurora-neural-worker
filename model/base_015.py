"""Mental Scene AI Experiment 015: visual event memory -> learned sequential reasoning -> speech.
Synthetic comic panels show actions, people, objects and conversations. At inference
only CNN-derived visual latent codes and question tokens enter neural networks.
No simulator event labels, temporal matching rules, or answer templates enter inference.
Simulator labels are used as supervised TRAINING targets and objective EVALUATION.
"""
from __future__ import annotations
import argparse, csv, json, math, re, time, zlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
SEED=2026121315
P=['ada','ben','cara']; LOC=['home','park','school']; ITEM=['ball','book']
ANS=P+LOC+ITEM+['yes','no','unknown','none']
T=16; H=32; W=48
NUM_TASKS=12
# The question templates deliberately vary in wording but do not cover natural language.
QUESTIONS=[
 ['who has the ball now ?', 'who is holding the ball at the end ?'],
 ['who has the book now ?', 'who is holding the book at the end ?'],
 ['who picked up the ball first ?', 'who was first to take the ball ?'],
 ['who most recently requested the ball ?', 'who asked about the ball last ?'],
 ['who was most recently asked about the book ?', 'who received the last book request ?'],
 ['where is the ball now ?', 'where did the ball end up ?'],
 ['where is the book now ?', 'where did the book end up ?'],
 ['where was cara last headed ?', 'where did cara go most recently ?'],
 ['who had the ball when ben last asked about it ?', 'when ben requested the ball last who had it ?'],
 ['did ada ask for the ball before ben took it ?', 'was ada asking about the ball before ben took it ?'],
 ['what did cara pick up last ?', 'which item did cara most recently take ?'],
 ['why did ben move ?', 'what was ben thinking when he walked ?'],
]
ALT_QUESTIONS=[
 'identify the final caretaker of the ball ?',
 'identify the final caretaker of the book ?',
 'name the earliest person to collect the ball ?',
 'tell me the latest person who wanted the ball ?',
 'identify the last recipient of a question about the book ?',
 'name the place where the ball currently is ?',
 'name the location of the book at the end ?',
 'to which location did cara travel most recently ?',
 'at ben s latest ball request who possessed the ball ?',
 'had ada already requested the ball by the time ben took it ?',
 'which item was last collected by cara ?',
 'explain ben s motivation for going somewhere ?',
]
# A word-by-word speaker learns the grammar, but it has only a closed response vocabulary.
RESPONSES=[]
for a in ANS:
 if a in P:RESPONSES.append(f'{a} was the person .')
 elif a in LOC:RESPONSES.append(f'it was at the {a} .')
 elif a in ITEM:RESPONSES.append(f'it was the {a} .')
 elif a=='yes':RESPONSES.append('yes it happened .')
 elif a=='no':RESPONSES.append('no it did not happen .')
 elif a=='unknown':RESPONSES.append('i cannot tell why .')
 else:RESPONSES.append('no item was taken .')
TOK=lambda s:re.findall(r"[a-z]+|[?.!]",s.lower())
VOC=['<pad>','<bos>','<eos>','<unk>']+sorted(set(TOK(' '.join(sum(QUESTIONS,[])+ALT_QUESTIONS+RESPONSES))))
WI={s:i for i,s in enumerate(VOC)}
MAXQ=max(len(TOK(s)) for s in sum(QUESTIONS,[])+ALT_QUESTIONS)+2
MAXA=max(len(TOK(s)) for s in RESPONSES)+2

def encode(s,n,bos=False):
 toks=(['<bos>']+TOK(s)+['<eos>']) if bos else TOK(s)
 return np.array(([WI.get(t,3) for t in toks]+[0]*n)[:n],dtype=np.int64)
def decode(ids):
 toks=[]
 for v in ids:
  s=VOC[int(v)]
  if s in ('<pad>','<eos>'):break
  if s!='<bos>':toks.append(s)
 return ' '.join(toks).replace(' .','.').replace(' ?','?')

# event [verb (0 TAKE,1 ASK,2 MOVE), actor, arg, recipient]
# For TAKE/ASK arg 0 ball, 1 book; for MOVE arg 0 home,1 park,2 school.
# Spoken question (ASK) is visualized as a bubble, not an English string.
def event_sequence(idx,split=0,n=T):
 rng=np.random.default_rng(SEED+1000003*split+idx*104729)
 skeleton=[(0,0)]*3+[(0,1)]*3+[(1,0)]*3+[(1,1)]*3+[(2,-1)]*4
 if n>16:skeleton += [(int(rng.integers(0,3)),int(rng.integers(0,2)))]*(0) # extra below
 while len(skeleton)<n:
  v=int(rng.integers(0,3));skeleton.append((v,-1 if v==2 else int(rng.integers(0,2))))
 skeleton=skeleton[:n];rng.shuffle(skeleton)
 ev=np.zeros((n,4),dtype=np.int16)
 for j,(verb,arg) in enumerate(skeleton):
  actor=int(rng.integers(0,3));target=(actor+1+int(rng.integers(0,2)))%3
  ev[j]=(verb,actor,int(rng.integers(0,3)) if verb==2 else arg,target if verb==1 else 3)
 return ev

def state_and_answers(ev):
 hold=np.array([0,1],dtype=np.int64);places=np.array([0,1,2],dtype=np.int64)
 history=[]
 for verb,actor,arg,recipient in ev:
  prev_hold=hold.copy();prev_places=places.copy()
  if verb==0:hold[arg]=actor
  elif verb==2:places[actor]=arg
  history.append((prev_hold,prev_places,hold.copy(),places.copy()))
 ans=np.empty(NUM_TASKS,dtype=np.int64)
 for item,task in [(0,0),(1,1)]:ans[task]=int(hold[item])
 take0=np.flatnonzero((ev[:,0]==0)&(ev[:,2]==0));take1=np.flatnonzero((ev[:,0]==0)&(ev[:,2]==1))
 ask0=np.flatnonzero((ev[:,0]==1)&(ev[:,2]==0));ask1=np.flatnonzero((ev[:,0]==1)&(ev[:,2]==1))
 ans[2]=int(ev[take0[0],1]) if len(take0) else 11
 ans[3]=int(ev[ask0[-1],1]) if len(ask0) else 11
 ans[4]=int(ev[ask1[-1],3]) if len(ask1) else 11
 ans[5]=int(3+places[hold[0]])
 ans[6]=int(3+places[hold[1]])
 ans[7]=int(3+places[2])
 asks_ben=np.flatnonzero((ev[:,0]==1)&(ev[:,1]==1)&(ev[:,2]==0))
 ans[8]=int(history[asks_ben[-1]][0][0]) if len(asks_ben) else 10
 ada_asks=np.flatnonzero((ev[:,0]==1)&(ev[:,1]==0)&(ev[:,2]==0))
 ben_takes=np.flatnonzero((ev[:,0]==0)&(ev[:,1]==1)&(ev[:,2]==0))
 ans[9]=8 if len(ada_asks) and len(ben_takes) and ada_asks[0]<ben_takes[-1] else 9
 caratakes=np.flatnonzero((ev[:,0]==0)&(ev[:,1]==2))
 ans[10]=int(6+ev[caratakes[-1],2]) if len(caratakes) else 11
 ans[11]=10  # hidden motivation cannot be inferred from visible behavior.
 return ans,history

COLORS=[(234,91,93),(74,145,234),(81,207,130)]
def avatar(d,x,y,person):
 c=COLORS[person];r=5
 if person==0:d.ellipse((x-r,y-r,x+r,y+r),fill=c)
 elif person==1:d.polygon([(x,y-r-1),(x-r-1,y+r),(x+r+1,y+r)],fill=c)
 else:d.rectangle((x-r,y-r,x+r,y+r),fill=c)

def item_icon(d,x,y,obj):
 if obj==0:d.ellipse((x-4,y-4,x+4,y+4),fill=(252,202,69),outline=(255,230,149))
 else:d.rectangle((x-4,y-4,x+4,y+4),fill=(186,118,241),outline=(226,176,252))

def location_icon(d,x,y,place):
 if place==0:
  d.polygon([(x-6,y),(x,y-6),(x+6,y)],fill=(236,183,113));d.rectangle((x-4,y,x+4,y+5),fill=(236,183,113))
 elif place==1:
  d.ellipse((x-5,y-6,x+5,y+2),fill=(71,195,83));d.rectangle((x-1,y+2,x+1,y+6),fill=(168,128,83))
 else:
  d.rectangle((x-6,y-4,x+6,y+5),fill=(150,173,221));d.rectangle((x-2,y,x+2,y+5),fill=(34,60,105));d.polygon([(x-7,y-4),(x,y-8),(x+7,y-4)],fill=(180,207,243))

def panel(event,idx=0,brightness=1.,jitter=1):
 verb,actor,arg,target=[int(v) for v in event]
 rng=np.random.default_rng(SEED+idx*109)
 dx=int(rng.integers(-jitter,jitter+1)) if jitter else 0
 dy=int(rng.integers(-jitter,jitter+1)) if jitter else 0
 im=Image.new('RGB',(W,H),(18,24,37));d=ImageDraw.Draw(im)
 # Frame marks convey sequence position only through ordered presentation, not embedded numeric index.
 d.line((1,1,W-2,1),fill=(55,59,73));d.line((1,H-2,W-2,H-2),fill=(55,59,73))
 avatar(d,9+dx,13+dy,actor)
 if verb==0: # TAKE: hand/collect arrow then object
  d.line((17,12,30,12),fill=(255,222,104),width=3);d.polygon([(27,8),(34,12),(27,16)],fill=(255,222,104))
  item_icon(d,39+dx,13+dy,arg)
  d.line((8,23,40,23),fill=(49,49,62),width=1)
 elif verb==1: # ASK: distinct speech cloud + recipient + object
  d.ellipse((19,4,31,15),outline=(243,244,247),width=2)
  d.polygon([(21,15),(24,15),(20,19)],fill=(243,244,247))
  avatar(d,40+dx,13+dy,target)
  item_icon(d,25,24,arg)
 else: # MOVE: blue path arrow plus place pictogram
  d.line((16,13,29,13),fill=(81,217,244),width=3);d.polygon([(28,8),(34,13),(28,18)],fill=(81,217,244))
  location_icon(d,40+dx,14+dy,arg)
  d.ellipse((21,24,23,26),fill=(81,217,244));d.ellipse((28,24,30,26),fill=(81,217,244))
 arr=np.asarray(im,dtype=np.float32)*brightness
 return np.clip(arr,0,255).astype(np.uint8).transpose(2,0,1)

def render_story(ev,split=0,variant='normal'):
 bright={'normal':1.,'dim':.72}.get(variant,1.)
 return np.stack([panel(e,idx=split*1003+j,brightness=bright,jitter=1) for j,e in enumerate(ev)])

def dataset(n,split,n_steps=T,paired=False):
 # Store only visual comic events and target answer labels. Hidden simulator events are retained separately
 # for BENCHMARK scoring and scripted reference only, never sent to the trained reasoner at inference.
 count=n*2 if paired else n
 x=np.zeros((count,n_steps,3,H,W),np.uint8)
 y=np.zeros((count,NUM_TASKS),np.int64)
 evs=np.zeros((count,n_steps,4),np.int16)
 states=np.zeros((count,n_steps,5),np.int64) # two object holders, three location IDs; supervised during training only
 for k in range(n):
  e=event_sequence(k,split,n_steps)
  pair=[e,e[::-1].copy()] if paired else [e]
  for ii,es in enumerate(pair):
   row=2*k+ii if paired else k
   x[row]=x[row-1,::-1].copy() if paired and ii==1 else render_story(es,idx_from_split(split,k,row))
   answers,hist=state_and_answers(es)
   y[row]=answers;evs[row]=es
   for j,(_,_,h,p) in enumerate(hist):states[row,j,:2]=h;states[row,j,2:]=p
 return x,y,evs,states

def idx_from_split(split,k,row):return split*1000+(k//5)

class VisualEncoder(nn.Module):
 def __init__(self,dim=48):
  super().__init__();self.dim=dim
  self.cnn=nn.Sequential(nn.Conv2d(3,12,5,2,2),nn.GELU(),nn.Conv2d(12,24,3,2,1),nn.GELU(),nn.Conv2d(24,24,3,2,1),nn.GELU(),nn.Flatten(),nn.Linear(24*4*6,dim),nn.LayerNorm(dim),nn.Tanh())
  self.verb=nn.Linear(dim,3);self.actor=nn.Linear(dim,3);self.arg=nn.Linear(dim,5);self.target=nn.Linear(dim,4)
 def forward(self,x):return self.cnn(x.float()/255.)
 def heads(self,z):return self.verb(z),self.actor(z),self.arg(z),self.target(z)

class StoryModel(nn.Module):
 def __init__(self,dim=48,hidden=80):
  super().__init__();self.encoder=VisualEncoder(dim)
  self.words=nn.Embedding(len(VOC),dim,padding_idx=0)
  self.qgru=nn.GRU(dim,hidden,batch_first=True)
  self.temporal=nn.GRU(dim,hidden,batch_first=True)
  self.query=nn.Linear(hidden,hidden)
  self.attn=nn.MultiheadAttention(hidden,4,batch_first=True)
  self.fuse=nn.Sequential(nn.Linear(hidden*3,hidden),nn.GELU(),nn.LayerNorm(hidden))
  self.head=nn.Linear(hidden,len(ANS))
  self.state=nn.Linear(hidden,5*3)
  self.decoder_init=nn.Linear(hidden,hidden)
  self.decoder=nn.GRU(dim,hidden,batch_first=True)
  self.out=nn.Linear(hidden,len(VOC))
 def embed_visual(self,frames):
  b,t=frames.shape[:2]
  return self.encoder(frames.reshape(b*t,3,H,W)).reshape(b,t,-1)
 def core(self,features,questions,mode='normal'):
  if mode=='blank':features=torch.zeros_like(features)
  elif mode=='last':features=torch.cat([torch.zeros_like(features[:,:-1]),features[:,-1:]],dim=1)
  elif mode=='bag':features=features.mean(1,keepdim=True).expand_as(features)
  elif mode=='reverse':features=features.flip(1)
  h,_=self.temporal(features)
  lens=questions.ne(0).sum(1).clamp(min=1).cpu()
  pack=nn.utils.rnn.pack_padded_sequence(self.words(questions),lens,batch_first=True,enforce_sorted=False)
  _,qh=self.qgru(pack);q=qh[-1]
  context,_=self.attn(self.query(q)[:,None,:],h,h,need_weights=False)
  rep=self.fuse(torch.cat([q,context[:,0,:],h[:,-1,:]],dim=-1))
  return self.head(rep),self.state(h).reshape(len(h),len(h[0]),5,3),rep
 def forward(self,features,questions,targets=None,mode='normal'):
  logits,states,rep=self.core(features,questions,mode)
  if targets is None:return logits,states,None
  z=torch.tanh(self.decoder_init(rep))[None]
  seq,_=self.decoder(self.words(targets[:,:-1]),z)
  return logits,states,self.out(seq)
 @torch.no_grad()
 def speak(self,features,questions,mode='normal'):
  self.eval();logits,_,rep=self.core(features,questions,mode)
  h=torch.tanh(self.decoder_init(rep))[None];inp=torch.full((len(rep),1),WI['<bos>'],dtype=torch.long,device=rep.device)
  out=[]
  for j in range(MAXA-1):
   seq,h=self.decoder(self.words(inp),h)
   inp=self.out(seq[:,-1,:]).argmax(-1).unsqueeze(1)
   out.append(inp[:,0])
  return logits.argmax(-1),torch.stack(out,dim=1)

def qa_sequences(y,task_ids,alternate=False):
 b=len(task_ids);q=np.zeros((b,MAXQ),np.int64);a=np.zeros((b,MAXA),np.int64)
 for j,t in enumerate(task_ids):
  sentence=ALT_QUESTIONS[t] if alternate else QUESTIONS[t][j%2]
  q[j]=encode(sentence,MAXQ);a[j]=encode(RESPONSES[int(y[j,t])],MAXA,bos=True)
 return q,a

def train_visual(model,steps=210,seed=SEED,bs=192):
 """Supervised image-to-event-field pretraining; not self-supervised concept learning."""
 torch.manual_seed(seed);torch.set_num_threads(2)
 rng=np.random.default_rng(seed)
 optimizer=torch.optim.AdamW(model.encoder.parameters(),lr=.003)
 losses=[]
 for step in range(steps):
  es=np.zeros((bs,4),np.int16)
  for i in range(bs):
   v=int(rng.integers(0,3));act=int(rng.integers(0,3))
   arg=int(rng.integers(0,3)) if v==2 else int(rng.integers(0,2))
   tar=(act+1+int(rng.integers(0,2)))%3 if v==1 else 3
   es[i]=(v,act,arg,tar)
  xx=np.stack([panel(e,idx=step*bs+i) for i,e in enumerate(es)])
  x=torch.from_numpy(xx);z=model.encoder(x);vo,ac,ar,ta=model.encoder.heads(z)
  targ=np.where(es[:,0]==2,es[:,2]+2,es[:,2])
  yy=[torch.from_numpy(es[:,col].astype(np.int64)) for col in (0,1)]+[torch.from_numpy(targ.astype(np.int64)),torch.from_numpy(es[:,3].astype(np.int64))]
  loss=sum(F.cross_entropy(o,g) for o,g in zip((vo,ac,ar,ta),yy))
  optimizer.zero_grad();loss.backward();optimizer.step()
  if (step+1)%30==0:
   pred=[o.argmax(-1).numpy() for o in (vo,ac,ar,ta)]
   metrics=[float(np.mean(p==g.numpy())) for p,g in zip(pred,yy)]
   losses.append({'step':step+1,'loss':round(float(loss.item()),3),'per_field_accuracy':[round(v,3) for v in metrics]})
   print('VISION',json.dumps(losses[-1]),flush=True)
 return losses

def encoded_cached(model,frames,batch=256):
 torch.set_num_threads(2);model.eval();out=[]
 with torch.no_grad():
  for i in range(0,len(frames),batch):out.append(model.embed_visual(torch.from_numpy(frames[i:i+batch])).numpy().astype(np.float16))
 return np.concatenate(out)

def eval_accuracy(model,features,labels,num_tasks=NUM_TASKS,mode='normal',alt=False,batch=320,with_speech=False):
 model.eval();tasks=np.tile(np.arange(num_tasks),int(math.ceil(len(features)/num_tasks)))[:len(features)].astype(np.int64)
 # A single task per indexed episode for speed. The ALL-TASK evaluation is separate.
 correct=np.zeros((num_tasks,2),np.int32)
 sample=[]
 with torch.no_grad():
  for i in range(0,len(features),batch):
   zz=features[i:i+batch];ty=tasks[i:i+batch]
   q,a=qa_sequences(labels[i:i+batch],ty,alternate=alt)
   x=torch.from_numpy(zz.astype(np.float32));qq=torch.from_numpy(q)
   if with_speech:
    pred,spoken=model.speak(x,qq,mode);actual=np.array([decode(z) for z in spoken.numpy()]);expected=np.array([decode(z[1:]) for z in a])
   else:
    logit,_,_=model.core(x,qq,mode);pred=logit.argmax(-1);actual=expected=None
   truth=labels[np.arange(i,i+len(ty)),ty]
   for t in range(num_tasks):
    inds=ty==t
    correct[t,0]+=int(inds.sum());correct[t,1]+=int((pred.numpy()[inds]==truth[inds]).sum())
   if with_speech:
    for j in range(min(12,len(ty))):
     sample.append({'task':int(ty[j]),'question':ALT_QUESTIONS[int(ty[j])] if alt else QUESTIONS[int(ty[j])][j%2],
      'expected':RESPONSES[int(truth[j])],'model_answer':ANS[int(pred[j])],'spoken':actual[j],
      'expected_sentence':expected[j], 'sentence_exact':bool(actual[j]==expected[j])})
 totals=correct.sum(0)
 return {'accuracy':float(totals[1]/totals[0]),'n':int(totals[0]),'by_task':{str(t):{'accuracy':float(correct[t,1]/correct[t,0]) if correct[t,0] else None,'n':int(correct[t,0])} for t in range(num_tasks)},'examples':sample[:12]}

# Simpler baseline deliberately cannot use temporal order; same model and number of parameters.
def train_reasoner(model,train,valid,epochs=10,steps_per_epoch=110,batch_size=160,lr=.002,aux_weight=.25,speech_weight=.3):
 torch.set_num_threads(2);torch.manual_seed(SEED+22)
 train_z,train_y,train_states=train
 val_z,val_y,_=valid
 # Event reader is frozen: training improves language and sequential binding, not the pixel codec.
 for p in model.encoder.parameters():p.requires_grad_(False)
 optimizer=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=lr)
 rng=np.random.default_rng(SEED+122)
 best=-1;curve=[]
 for ep in range(epochs):
  t0=time.time();model.train();avg=0
  for st in range(steps_per_epoch):
   ii=rng.integers(0,len(train_z),size=batch_size)
   ts=rng.integers(0,NUM_TASKS,size=batch_size)
   q,a=qa_sequences(train_y[ii],ts)
   feats=torch.from_numpy(train_z[ii].astype(np.float32));qt=torch.from_numpy(q);targ=torch.from_numpy(train_y[ii,ts]);words=torch.from_numpy(a)
   pred,states,speech=model(feats,qt,words)
   loss=F.cross_entropy(pred,targ)
   if aux_weight:
    # Supervised world-state targets teach tracking; no supplied state used at test time.
    target_states=torch.from_numpy(train_states[ii])
    loss+=aux_weight*sum(F.cross_entropy(states[:,:,slot,:].reshape(-1,3),target_states[:,:,slot].reshape(-1)) for slot in range(5))/5
   if speech_weight:
    loss+=speech_weight*F.cross_entropy(speech.reshape(-1,len(VOC)),words[:,1:].reshape(-1),ignore_index=0)
   optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);optimizer.step()
   avg+=float(loss.item())
  val=eval_accuracy(model,val_z.astype(np.float32),val_y)
  rec={'epoch':ep+1,'loss':round(avg/steps_per_epoch,3),'val_accuracy':round(val['accuracy'],4),'seconds':round(time.time()-t0,2)}
  curve.append(rec);print('REASON',json.dumps(rec),flush=True)
  if val['accuracy']>best:
   best=val['accuracy'];torch.save({'model':model.state_dict(),'epoch':ep+1,'parameters':sum(p.numel() for p in model.parameters())},ROOT/'model_015.pt')
 model.load_state_dict(torch.load(ROOT/'model_015.pt',weights_only=False,map_location='cpu')['model'])
 return curve

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--train-worlds',type=int,default=4500);ap.add_argument('--val-worlds',type=int,default=600);ap.add_argument('--test-worlds',type=int,default=1200);ap.add_argument('--epochs',type=int,default=12);ap.add_argument('--steps',type=int,default=100);ap.add_argument('--visual-steps',type=int,default=210)
 args=ap.parse_args()
 print('DATA',flush=True)
 train=dataset(args.train_worlds,0);val=dataset(args.val_worlds,1);test=dataset(args.test_worlds,2,paired=True)
 model=StoryModel();vl=train_visual(model,args.visual_steps)
 print('CACHE VISUAL MEMORIES',flush=True)
 tz=encoded_cached(model,train[0]);vz=encoded_cached(model,val[0]);ez=encoded_cached(model,test[0]);
 torch.save({'model':model.encoder.state_dict(),'visual_steps':args.visual_steps},ROOT/'visual_reader_015.pt')
 np.savez_compressed(ROOT/'test_visual_memory_015.npz',latents=ez.astype(np.float16),answers=test[1],events=test[2],world_states=test[3])
 curve=train_reasoner(model,(tz,train[1],train[3]),(vz,val[1],val[3]),epochs=args.epochs,steps_per_epoch=args.steps)
 (ROOT/'learning_curve_015.json').write_text(json.dumps({'vision':vl,'reasoning':curve},indent=2))
 results={}
 for mode in ['normal','blank','last','bag','reverse']:
  results[mode]=eval_accuracy(model,ez,test[1],mode=mode,with_speech=(mode=='normal'))
 results['untrained_word_order']=eval_accuracy(model,ez,test[1],mode='normal',alt=True)
 results['test_worlds']=args.test_worlds*2
 results['train_worlds']=args.train_worlds
 results['trained_reader_parameters']=sum(p.numel() for p in model.encoder.parameters())
 results['whole_model_parameters']=sum(p.numel() for p in model.parameters())
 results['latent_code_size_bytes_per_panel']=int(ez.shape[-1])
 results['test_compressed_float16_bytes']=int(ez.nbytes)
 results['test_original_rgb_bytes']=int(test[0].nbytes)
 results['test_raw_zlib_bytes']=len(zlib.compress(test[0].tobytes(),6))
 results['test_latent_zlib_bytes']=len(zlib.compress(ez.tobytes(),6))
 results['model_checkpoint_bytes']=int((ROOT/'model_015.pt').stat().st_size)
 # paired same events reversing and paired truth changes
 y=test[1];e=test[2];results['paired_same_events_reverse']=bool(np.all(e[::2]==e[1::2,::-1]))
 results['paired_changed_target_fraction']=float(np.mean(np.any(y[::2]!=y[1::2],axis=1)))
 (ROOT/'results_015.json').write_text(json.dumps(results,indent=2))
 print('DONE',json.dumps({k:results[k]['accuracy'] for k in ('normal','blank','last','bag','reverse','untrained_word_order')}),flush=True)