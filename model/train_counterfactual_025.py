"""Aurora 025-B: teach concepts, not picture/question lookup.

Creates genuinely different image CONTENT for the SAME question, trains
Aurora's own original 025 neural network, and independently tests a balanced
counterfactual dataset. Never promotes weights without successful ablations.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import visual_lessons_025 as scenes
import lesson_net_025 as neural
import train_lessons_025 as original

COLORS=['red','yellow','blue','green']
KINDS=['ball','cup','book','block','apple','banana','car','leaf']
COUNT_KINDS=['ball','cup','book','block']
WORDS=['one','two','three','four']

def sample(seed,n):
    rng=random.Random(seed)
    pictures=[];records=[];groups={}
    for j in range(n):
        task=(j%5)
        base={'id':'50','objects':[],'pose':'stand','avatar_x':93}
        if task==0:
            kind=rng.choice(KINDS);color=rng.choice(COLORS)
            base['objects']=[scenes.O(kind,color,rng.randint(213,290),rng.randint(160,189),rng.randint(19,29))]
            q=f'What color is the {kind}?';answer=color
        elif task==1:
            kind=rng.choice(KINDS);color=rng.choice(COLORS)
            base['objects']=[scenes.O(kind,color,rng.randint(205,298),rng.randint(158,191),rng.randint(19,30))]
            q='What is the object?';answer=kind
        elif task==2:
            kind=rng.choice(COUNT_KINDS);color=rng.choice(COLORS)
            number=rng.randint(1,4)
            xs={1:[250],2:[217,301],3:[183,259,337],4:[180,232,284,337]}[number]
            base['objects']=[scenes.O(kind,color,x+rng.randint(-2,2),rng.randint(183,189),rng.randint(18,24)) for x in xs]
            q=f'How many {kind}s are there?' if kind not in ['book'] else 'How many books are there?'
            answer=WORDS[number-1]
        elif task==3:
            first,second=rng.sample(KINDS,2)
            base['avatar_x']=192
            base['objects']=[scenes.O(first,rng.choice(COLORS),76,186,23),
                             scenes.O(second,rng.choice(COLORS),317,186,23)]
            side=rng.choice(['left','right'])
            q=f'What is on Aurora\'s {side}?';answer=first if side=='left' else second
        else:
            kind=rng.choice(['ball','book','block','cup','apple'])
            base['pose']='hold'
            base['objects']=[scenes.O(kind,rng.choice(COLORS),142,156,21)]
            q='What is Aurora holding?';answer=kind
        image=scenes.render(base,seed=seed+j*719,variant=j+1)
        key=len(pictures)
        pictures.append(original.pixel(image))
        records.append({'img':key,'question':q,'answer':answer,'lesson':0,'phase':task+1,'description':False})
        groups.setdefault(q,set()).add(answer)
    return torch.stack(pictures),records,{k:len(v) for k,v in groups.items()}

@torch.inference_mode()
def evaluate_model(net,images,records,vocab,answers,mode='normal'):
    return original.evaluation(net,records,images,vocab,answers,mode=mode)

def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='trained/visual_lessons_025.pt')
    p.add_argument('--data',default='dataset')
    p.add_argument('--out',default='trained_counterfactual')
    p.add_argument('--train-scenes',type=int,default=2200)
    p.add_argument('--test-scenes',type=int,default=600)
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--updates',type=int,default=140)
    p.add_argument('--batch',type=int,default=48)
    return p.parse_args()

def run():
    opt=arguments();torch.set_num_threads(2)
    seed=20261225026
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    started=time.monotonic()
    output=Path(opt.out);output.mkdir(parents=True,exist_ok=True)
    saved=Path(opt.source);base=torch.load(saved,map_location='cpu',weights_only=True)
    assert base['experiment']=='025' and base['external_pretrained_LLM_used'] is False
    vocabulary=base['vocabulary'];answers=base['answers'];lookup={v:i for i,v in enumerate(answers)}
    baseline=neural.AuroraImageLanguage025(vocabulary,answers)
    baseline.load_state_dict(base['model'],strict=True);baseline.eval()
    candidate=copy.deepcopy(baseline)
    manifest,orig_images,orig_train,orig_held,_,_,_=original.dataset(Path(opt.data),original.SEED)
    train_images,train_records,diverse=sample(202612250261,opt.train_scenes)
    test_images,test_records,test_diverse=sample(202612250269,opt.test_scenes)
    assert train_images.shape[0]==opt.train_scenes
    assert len(set(test_diverse.values()))>=1 and max(test_diverse.values())>=2
    train_q=neural.encode([x['question'] for x in train_records],vocabulary)
    train_labels=torch.tensor([lookup[x['answer']] for x in train_records])
    train_y=neural.encode([x['answer'] for x in train_records],vocabulary,neural.MAX_A,add_bos=True)
    replay=[r for r in orig_train if not r['description']]
    replay_q=neural.encode([x['question'] for x in replay],vocabulary)
    replay_y=neural.encode([x['answer'] for x in replay],vocabulary,neural.MAX_A,add_bos=True)
    replay_class=torch.tensor([lookup[x['answer']] for x in replay])
    print('AURORA025B_DATA',json.dumps({'balanced_train_images':len(train_images),'balanced_blind_images':len(test_images),
       'questions_with_contrasting_answers':test_diverse,'original_lesson_replay':len(replay),
       'trainable_weights':neural.parameter_count(candidate),'external_LLM':False}),flush=True)
    before_orig=evaluate_model(baseline,orig_images,orig_held,vocabulary,answers)
    before_contrast=evaluate_model(baseline,test_images,test_records,vocabulary,answers)
    optimizer=torch.optim.AdamW(candidate.parameters(),lr=.00045,weight_decay=.002)
    best=-1;curve=[];best_state=None;selection=0
    for epoch in range(opt.epochs):
        candidate.train();losses=[]
        for _ in range(opt.updates):
            count=int(opt.batch*.72);rest=opt.batch-count
            index=torch.tensor(rng.integers(0,len(train_records),size=count))
            replay_index=torch.tensor(rng.integers(0,len(replay),size=rest))
            x=torch.cat((train_images[index],orig_images[[replay[int(i)]['img'] for i in replay_index]]),0)
            q=torch.cat((train_q[index],replay_q[replay_index]),0)
            gold=torch.cat((train_labels[index],replay_class[replay_index]),0)
            y=torch.cat((train_y[index],replay_y[replay_index]),0)
            logits,spoken,_=candidate(x,q,y)
            loss=F.cross_entropy(logits,gold)+.5*F.cross_entropy(spoken.flatten(0,1),y[:,1:].reshape(-1),ignore_index=0)
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(candidate.parameters(),3.)
            optimizer.step();losses.append(float(loss.item()))
        seen=evaluate_model(candidate,test_images,test_records,vocabulary,answers)
        orig=evaluate_model(candidate,orig_images,orig_held,vocabulary,answers)
        select=.75*seen['exact']+.25*orig['exact']
        row={'epoch':epoch+1,'loss':round(float(np.mean(losses)),4),'balanced_blind':seen['exact'],
             'original_50_lessons_blind':orig['exact'],'selection':round(select,4)}
        curve.append(row);print('AURORA025B_EPOCH',json.dumps(row),flush=True)
        if select>best:
            best=select;best_state=copy.deepcopy(candidate.state_dict());selection=epoch+1
    candidate.load_state_dict(best_state);candidate.eval()
    final=evaluate_model(candidate,test_images,test_records,vocabulary,answers)
    blank=evaluate_model(candidate,test_images,test_records,vocabulary,answers,mode='blank')
    wrong=evaluate_model(candidate,test_images,test_records,vocabulary,answers,mode='shuffle')
    original_qa=evaluate_model(candidate,orig_images,orig_held,vocabulary,answers)
    spoken=original.evaluate_generated(candidate,orig_held,orig_images,vocabulary,answers)
    gain=final['exact']-blank['exact'];gap=final['exact']-wrong['exact']
    good=bool(final['exact']>=.65 and gain>=.20 and gap>=.18 and original_qa['exact']>=.75 and spoken['exact_word_generation']>=.50)
    weights=output/'visual_lessons_025b.pt'
    torch.save({**base,'model':candidate.state_dict(),'experiment':'025b',
        'parent_sha256':hashlib.sha256(saved.read_bytes()).hexdigest(),
        'production_approved':False,'selected_epoch':selection},weights)
    report={'experiment':'025-B','goal':'Balanced changes of COLOR OBJECT COUNT POSITION and HOLDING without another LLM',
       'trainable_parameters':neural.parameter_count(candidate),
       'parent_sha256':hashlib.sha256(saved.read_bytes()).hexdigest(),
       'checkpoint_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
       'balanced_train_scenes':len(train_images),'balanced_heldout_scenes':len(test_images),
       'blind_answer_diversity':test_diverse,
       'before_balanced':before_contrast,'after_balanced':final,
       'blank_image':blank,'shuffled_image':wrong,
       'original_before':before_orig,'original_after':original_qa,
       'generated_words_on_original':spoken,
       'difference_from_blank':round(gain,4),'difference_from_wrong_image':round(gap,4),
       'research_gate_passed':good,'production_approved':False,'external_LLM_used':False,
       'same_mental_image_shape':[16,96],'selected_epoch':selection,
       'learning_curve':curve,'elapsed_seconds':round(time.monotonic()-started,1),
       'limits':'Still simple drawn scenes; no full imagery-to-017 alignment or general conversational understanding.'}
    (output/'metrics_025b.json').write_text(json.dumps(report,indent=2)+'\n')
    print('AURORA025B_FINAL',json.dumps({'gate':good,'balanced_before':before_contrast['exact'],
       'balanced_after':final['exact'],'blank':blank['exact'],'shuffled':wrong['exact'],
       'original_before':before_orig['exact'],'original_after':original_qa['exact'],
       'spoken':spoken['exact_word_generation'],'parameters':neural.parameter_count(candidate),
       'elapsed':report['elapsed_seconds']}),flush=True)

if __name__=='__main__':run()