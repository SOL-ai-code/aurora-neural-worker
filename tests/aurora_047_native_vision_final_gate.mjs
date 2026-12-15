/**
 * Experiment 047: ORIGINAL Aurora final shadow predictor -> native brain gate.
 *
 * This file is a reproductible, read-only test. It NEVER deploys model weights,
 * overwrites 128-channel native neurons, edits autobiography, creates an agent,
 * issues any motor command, or changes original language abilities.
 *
 * PRIVATE FIXTURE (never commit):
 * {"pairs":[{"before_id":18,"action_id":308,"after_id":19,
 *  "kind":"orient_to","parameters":{"target":{"x":...,"y":...}},
 *  "before_pose":{"x":...,"z":...,"motor_authority_pose_sync_verified":true},
 *  "after_pose":{"motor_authority_pose_sync_verified":true},
 *  "before_rgb":[48 floats],"after_rgb":[48 floats],"intervening":1}, ...]}
 *
 * Exactly four existing certified original action/eye intervals; 20->21 is
 * temporally isolated but spanned separate interrupted GitHub workflows.
 * Action parameters are read from completed native action records; they were
 * NOT independently frozen before execution. Therefore accuracy on these
 * historical folds cannot itself prove prospective pre-action prediction.
 *
 * Usage: node tests/aurora_047_native_vision_final_gate.mjs <private.json>
 *        node tests/aurora_047_native_vision_final_gate.mjs <private.json> --strict
 *
 * --strict fails CI when integration requirements are not satisfied.
 */
import {readFileSync} from 'node:fs';

const [fixture, strictFlag] = process.argv.slice(2);
if (!fixture) {
  console.error('Usage: node tests/aurora_047_native_vision_final_gate.mjs <private.json> [--strict]');
  process.exit(2);
}
const sample = JSON.parse(readFileSync(fixture, 'utf8'));
const samples = sample.pairs;
if (!Array.isArray(samples) || samples.length<4)
  throw Error('At least four original neural single-action eye pairs needed');
const mse=(a,b)=>a.reduce((sum,v,i)=>sum+(v-b[i])**2,0)/a.length;

const X = samples.map((p,i)=>{
  if (!(Number.isInteger(p.before_id) && Number.isInteger(p.after_id)
        && Number.isInteger(p.action_id)) || (i>0 && p.before_id<=samples[i-1].before_id))
    throw Error('Nonchronological or missing original eye/action identifiers');
  if (p.intervening!==1
      || p.before_pose?.motor_authority_pose_sync_verified!==true
      || p.after_pose?.motor_authority_pose_sync_verified!==true
      || p.before_rgb?.length!==48 || p.after_rgb?.length!==48
      || [...p.before_rgb,...p.after_rgb].some(v=>!Number.isFinite(v)))
    throw Error('Unsynchronized, confounded, or invalid original RGB48 record');
  const target=p.parameters?.target??p.parameters?.destination;
  if (!target||![target.x,target.y,p.before_pose.x,p.before_pose.z].every(Number.isFinite)
      || !['orient_to','walk_to'].includes(p.kind))
    throw Error('Unknown or unverifiable native action plan');
  const input=[+(p.kind==='orient_to'),+(p.kind==='walk_to'),
    (target.x-4*p.before_pose.x)/20,(target.y-4*p.before_pose.z)/20];
  return {before_id:p.before_id,action_id:p.action_id,after_id:p.after_id,
    kind:p.kind,x:input,pre:p.before_rgb,post:p.after_rgb,
    delta:p.after_rgb.map((v,j)=>v-p.before_rgb[j])};
});

function trainAndPredict(train,test,lambda=1.0){
  const d=4,y=48;
  const avgX=Array.from({length:d},(_,j)=>train.reduce((s,o)=>s+o.x[j],0)/train.length);
  const avgDelta=Array.from({length:y},(_,j)=>train.reduce((s,o)=>s+o.delta[j],0)/train.length);
  const xc=train.map(o=>o.x.map((v,j)=>v-avgX[j]));
  const tc=test.x.map((v,j)=>v-avgX[j]);
  const matrix=Array.from({length:d},(_,i)=>Array.from({length:d+y},
    (_,j)=>j<d&&i===j?lambda:0));
  for(let k=0;k<train.length;k++) for(let i=0;i<d;i++){
    for(let j=0;j<d;j++)matrix[i][j]+=xc[k][i]*xc[k][j];
    for(let j=0;j<y;j++)matrix[i][d+j]+=xc[k][i]*(train[k].delta[j]-avgDelta[j]);
  }
  for(let i=0;i<d;i++){
    const pivot=matrix[i][i];
    if(!Number.isFinite(pivot)||pivot<1e-12)throw Error('Invalid ridge system');
    for(let j=i;j<d+y;j++)matrix[i][j]/=pivot;
    for(let k=0;k<d;k++)if(k!==i){
      const v=matrix[k][i];
      for(let j=i;j<d+y;j++)matrix[k][j]-=v*matrix[i][j];
    }
  }
  const projected=avgDelta.map((v,j)=>v+tc.reduce((s,u,i)=>s+u*matrix[i][d+j],0));
  return {pred:test.pre.map((v,j)=>v+projected[j]),
    mean:test.pre.map((v,j)=>v+avgDelta[j])};
}

const folds=[];
for(let i=2;i<X.length;i++){
  const earlier=X.slice(0,i),test=X[i],model=trainAndPredict(earlier,test);
  const score={
    after_eye:test.after_id,
    action:test.action_id,
    kind:test.kind,
    examples_used_for_training:earlier.length,
    learned_mse:mse(test.post,model.pred),
    still_frame_mse:mse(test.post,test.pre),
    past_mean_delta_mse:mse(test.post,model.mean),
    heldout_action_kind_seen_before:earlier.some(x=>x.kind===test.kind)
  };
  score.wins_vs_still=score.learned_mse<score.still_frame_mse;
  score.wins_vs_mean=score.learned_mse<score.past_mean_delta_mse;
  folds.push(score);
}
const avg=k=>folds.reduce((s,f)=>s+f[k],0)/folds.length;
const quality={
  n_original_action_pairs:X.length,
  chronological_holdouts:folds.length,
  input_dimensions:4,
  output_dimensions:48,
  ridge_lambda:1,
  mean_learned_mse:avg('learned_mse'),
  mean_still_frame_mse:avg('still_frame_mse'),
  mean_past_mean_delta_mse:avg('past_mean_delta_mse'),
  learned_wins_vs_still:folds.filter(x=>x.wins_vs_still).length,
  learned_wins_vs_mean:folds.filter(x=>x.wins_vs_mean).length,
  folds
};
const prospectiveWorkflows=sample.full_successful_prospective_workflows??0;
const prospectiveIntentsCertified=sample.preaction_intents_frozen??false;
const gates={
  enough_real_workflows:prospectiveWorkflows>=5,
  enough_independent_holdouts:folds.length>=10,
  image_and_intention_both_frozen_before_movement:prospectiveIntentsCertified===true,
  learned_mse_better_than_unchanged:quality.mean_learned_mse<.9*quality.mean_still_frame_mse,
  learned_mse_better_than_past_mean:quality.mean_learned_mse<.9*quality.mean_past_mean_delta_mse,
  multiple_action_kinds_tested:folds.some(f=>f.kind==='walk_to')
    &&folds.some(f=>f.kind==='orient_to')
    &&folds.every(f=>f.heldout_action_kind_seen_before)
};
const approved=Object.values(gates).every(Boolean);
console.log(JSON.stringify({
  experiment:'047',title:'Final original-Aurora native neural vision acceptance',
  method:'4x48 original from-scratch ridge mapping, chronological unseen-frame holdouts',
  quality,gates,
  integration_approved:approved,
  native_motor_and_language_untouched:true,
  method_limit:'Stored completed native action parameters are a retrospective surrogate for planned intention; no time-frozen pre-action intent has been demonstrated.',
  no_pretrained_model:true,
  no_new_native_weight_or_autobiography_mutation:true,
  no_model_promotion_in_this_script:true
},null,2));
if(!approved && strictFlag==='--strict')process.exitCode=1;
