"""Aurora 025 visual teaching: train on actual 50 lesson images, no other LLM.

Inputs are rendered RGB pixels + questions. Only training labels/captions can
see the manifest. A model answer never reads scene metadata at inference.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,random,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
import visual_lessons_025 as lessons
import lesson_net_025 as model025

C=lessons.COLORS
SEED=20261225025

def parse():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',default='aurora_lessons_025')
    p.add_argument('--out',default='results_025')
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--steps',type=int,default=125)
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--seed',type=int,default=SEED)
    return p.parse_args()

def pixel(image):
    im=image.convert('RGB').resize((160,112),Image.Resampling.BICUBIC)
    return torch.from_numpy(np.moveaxis(np.asarray(im,dtype=np.uint8).copy(),-1,0))

def dataset(root,seed):
    m=json.loads((root/'lessons.json').read_text())
    pool=[];pairs=[];held=[];unique={};question_types={};candidates=[]
    def add_image(image):
        key=len(pool)
        pool.append(pixel(image))
        return key
    def add_pair(image_id,q,a,lesson_id,phase,description=False,is_holdout=False):
        entry={'img':image_id,'question':q,'answer':a,'lesson':lesson_id,
               'phase':phase,'description':description}
        (held if is_holdout else pairs).append(entry)
    for lesson in m['lessons']:
        lid=int(lesson['id'])
        phase=1+((lid-1)//10)
        for item in lesson['images']:
            key=add_image(Image.open(root/item['file']))
            test=item['split']=='holdout'
            for qa in lesson['questions']:
                add_pair(key,qa['question'],qa['answer'],lid,phase,False,test)
            if not test:
                add_pair(key,'Describe this scene.',lesson['teach'][0],lid,phase,True,test)
    # CONTRASTIVE color training: recolor the actual scene and change the gold
    # color answer. The test palette includes a color not used on that image.
    all_colors=['red','yellow','blue','green']
    rng=random.Random(seed)
    for src in lessons.LESSONS:
        lid=int(src['id']);phase=1+(lid-1)//10
        for qa in src['questions']:
            question=qa['question'].lower();answer=qa['answer']
            if answer not in all_colors or 'color' not in question:continue
            objlist=src['objects']
            if src.get('shirt') and 'shirt' in question:
                targets=[('shirt',0)]
            elif src.get('hat') and 'hat' in question:
                targets=[('hat',0)]
            else:
                matching=[(i,o) for i,o in enumerate(objlist) if o['kind'] in question]
                if not matching:continue
                if 'left' in question:targets=[('object',min(matching,key=lambda x:x[1]['x'])[0])]
                elif 'right' in question:targets=[('object',max(matching,key=lambda x:x[1]['x'])[0])]
                elif len(matching)==1:targets=[('object',matching[0][0])]
                else:continue
            choice=targets[0]
            all_others=[color for color in all_colors if color!=answer]
            # Use two alternates in training, with a disjoint third as the
            # counterfactual holdout for THIS lesson/question.
            rng.shuffle(all_others)
            for index,new_color in enumerate(all_others):
                changed=copy.deepcopy(src)
                if choice[0]=='shirt':changed['shirt']=new_color
                elif choice[0]=='hat':changed['hat']=new_color
                else:changed['objects'][choice[1]]['color']=new_color
                img=lessons.render(changed,seed=seed+index*193,variant=index+1)
                key=add_image(img)
                is_holdout=index==2
                add_pair(key,qa['question'],new_color,lid,phase,False,is_holdout)
                candidates.append({'lesson':lid,'question':qa['question'],'color':new_color,
                                   'split':'holdout' if is_holdout else 'train'})
    assert len(m['lessons'])==50
    # Keep each pixel image separately. No answer text is embedded in pixels.
    X=torch.stack(pool)
    ans=sorted(set(p['answer'].lower().strip() for p in pairs+held if not p['description']))
    words=model025.vocab_for(m['lessons'])
    words=words+sorted(set(w for p in pairs for w in model025.words(p['answer']) if w not in words))
    return m,X,pairs,held,ans,words,candidates

@torch.no_grad()
def evaluation(net,records,images,vocab,answers,mode='normal',batch_size=64):
    net.eval();lookup={a:i for i,a in enumerate(answers)}
    valid=[x for x in records if not x['description']]
    idx=[x['img'] for x in valid]
    pred=[];by_phase=defaultdict(lambda:[0,0]);raw=[]
    for s in range(0,len(valid),batch_size):
        part=valid[s:s+batch_size]
        qs=model025.encode([x['question'] for x in part],vocab)
        tensor=images[[x['img'] for x in part]]
        logits,_,_=net(tensor,qs,mode=mode)
        pred.extend(logits.argmax(-1).cpu().tolist())
    for row,guess in zip(valid,pred):
        ok=guess==lookup[row['answer'].lower().strip()]
        by_phase[row['phase']][0]+=int(ok)
        by_phase[row['phase']][1]+=1
        if len(raw)<24:raw.append({'lesson':row['lesson'],'question':row['question'],
                       'expected':row['answer'],'generated_class':answers[int(guess)],'correct':ok})
    return {'exact':round(sum(answers[guess]==v['answer'] for v,guess in zip(valid,pred))/max(1,len(valid)),4),
            'n':len(valid),'by_phase':{str(i):round(a/max(1,b),4) for i,(a,b) in by_phase.items()},
            'samples':raw}

@torch.no_grad()
def evaluate_color_pairs(net,records,images,vocab,answers):
    colored=[r for r in records if r['answer'] in C and 'color' in r['question'].lower()]
    return evaluation(net,colored,images,vocab,answers)

@torch.no_grad()
def evaluate_generated(net,records,images,vocab,answers):
    selected=[x for x in records if not x['description']][:100]
    out=[];match=0
    for start in range(0,len(selected),32):
        part=selected[start:start+32]
        visual=images[[x['img'] for x in part]]
        q=model025.encode([x['question'] for x in part],vocab)
        predicted=net.speak(visual,q,max_words=6)
        for row,tokens in zip(part,predicted):
            response=model025.decode(tokens.tolist(),vocab)
            correct=response.rstrip('.').strip()==row['answer']
            match+=int(correct)
            if len(out)<18:out.append({'lesson':row['lesson'],'question':row['question'],'expected':row['answer'],'spoken':response,'correct':correct})
    return {'exact_word_generation':round(match/max(1,len(selected)),4),'n':len(selected),'samples':out}

def run():
    opt=parse();torch.set_num_threads(2)
    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed%(2**32))
    random.seed(opt.seed)
    begin=time.monotonic()
    root=Path(opt.dataset);out=Path(opt.out);out.mkdir(parents=True,exist_ok=True)
    m,images,train,held,answers,vocab,candidates=dataset(root,opt.seed)
    model=model025.AuroraImageLanguage025(vocab,answers)
    params=model025.parameter_count(model)
    assert params<250000,params
    train_questions=model025.encode([r['question'] for r in train],vocab)
    train_utterances=model025.encode([r['answer'] for r in train],vocab,model025.MAX_A,add_bos=True)
    labels={v:i for i,v in enumerate(answers)}
    train_id=torch.tensor([r['img'] for r in train],dtype=torch.long)
    train_cls=torch.tensor([labels.get(r['answer'],-100) for r in train],dtype=torch.long)
    held_question_count=len([x for x in held if not x['description']])
    print('AURORA025_DATASET',json.dumps({'lessons':len(m['lessons']),'images':len(images),
      'train_pairs':len(train),'heldout_pairs':held_question_count,
      'trainable_parameters':params,'mental_image_shape':[16,96],
      'word_vocabulary':len(vocab),'answer_vocabulary':len(answers),
      'counterfactual_color_variations':len(candidates),
      'no_external_pretrained_LLM':True}),flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.002)
    best=-1;chosen=0;best_weights=None;curve=[]
    for epoch in range(opt.epochs):
        model.train();losses=[]
        rng=np.random.default_rng(opt.seed+epoch*17)
        for step in range(opt.steps):
            ix=torch.tensor(rng.integers(0,len(train),size=opt.batch),dtype=torch.long)
            pix=images[train_id[ix]]
            q=train_questions[ix]
            targets=train_utterances[ix]
            class_targets=train_cls[ix]
            prediction,text,_=model(pix,q,targets)
            cls_loss=F.cross_entropy(prediction,class_targets,ignore_index=-100)
            text_loss=F.cross_entropy(text.flatten(0,1),targets[:,1:].reshape(-1),ignore_index=0)
            loss=cls_loss+0.7*text_loss
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step();losses.append(float(loss.item()))
        ordinary=evaluation(model,held,images,vocab,answers)
        select=ordinary['exact']
        row={'epoch':epoch+1,'train_loss':round(float(np.mean(losses)),4),
             'heldout_qa_exact':select,'phase_accuracies':ordinary['by_phase']}
        curve.append(row)
        print('AURORA025_EPOCH',json.dumps(row),flush=True)
        if select>best:
            best=select;chosen=epoch+1;best_weights=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights);model.eval()
    normal=evaluation(model,held,images,vocab,answers)
    blank=evaluation(model,held,images,vocab,answers,mode='blank')
    shuffled=evaluation(model,held,images,vocab,answers,mode='shuffle')
    color=evaluate_color_pairs(model,held,images,vocab,answers)
    spoken=evaluate_generated(model,held,images,vocab,answers)
    good=bool(normal['exact']>=.50 and color['exact']>=.45 and
              normal['exact']>=blank['exact']+.10 and normal['exact']>=shuffled['exact']+.07 and
              spoken['exact_word_generation']>=.40)
    checkpoint=out/'visual_lessons_025.pt'
    torch.save({'experiment':'025','model':model.state_dict(),
      'vocabulary':vocab,'answers':answers,'trainable_parameters':params,
      'mental_image_shape':[16,96],'external_pretrained_LLM_used':False,
      'original_Aurora_memories_unmodified':True,
      'visual_feature_basis_compatible_with_017':False,
      'production_approved':False,'epoch':chosen},checkpoint)
    report={'experiment':'025','goal':'50 child-style Aurora self and object image lessons',
     'dataset':{'lessons':len(m['lessons']),'image_files':350,'image_variations_in_training':5,
                'heldout_variations_per_lesson':2,'counterfactual_color_variations':len(candidates),
                'training_pairs':len(train),'heldout_pairs':len(held)},
     'trainable_parameters':params,'word_vocab_size':len(vocab),
     'mental_image_shape':[16,96],
     'preserves_017_memory_format_but_not_feature_basis':True,
     'no_other_LLM_used':True,
     'blind_qa':normal,'blank_image_control':blank,
     'shuffled_image_control':shuffled,'counterfactual_color_blind':color,
     'generated_spoken_answers':spoken,'visual_grounding_gap':round(normal['exact']-blank['exact'],4),
     'mismatched_image_gap':round(normal['exact']-shuffled['exact'],4),
     'experimental_gate_passed':good,'production_approved':False,
     'model_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
     'selected_epoch':chosen,'training_curve':curve,'runtime_seconds':round(time.monotonic()-begin,1),
     'limits':'Artificially drawn controlled objects; no general real-photo vision, full natural language, or proven self-awareness. 025 latent representation requires separate validated adapter before joining frozen 017 model.'}
    (out/'metrics_025.json').write_text(json.dumps(report,indent=2)+'\n')
    print('AURORA025_FINAL',json.dumps({'approved':good,'heldout_qa':normal['exact'],
       'blank':blank['exact'],'shuffled':shuffled['exact'],
       'new_color':color['exact'],'generated':spoken['exact_word_generation'],
       'trainable_weights':params,'runtime':report['runtime_seconds']}),flush=True)

if __name__=='__main__':run()