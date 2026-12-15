/**
 * Aurora Experiment 039: small ORIGINAL visual-to-neural shadow bridge.
 *
 * The only inputs are compact 48-number RGB patch means from Aurora's own
 * original eye, immutable pre-holdout visual models, and the native neural
 * firings temporally associated with those real observations.
 *
 * PRIVATE FIXTURE (NEVER COMMIT):
 * {
 *   "frames":[{"id":2,"x":[48 numbers]}, ...],
 *   "models":[{"rev":3,"trained_to":6,"rank":4,
 *             "mu":[48 numbers],"w":[384 numbers]}, ...],
 *   "neural":[{"id":2,"region":"visual","y":[128 numbers]}, ...],
 *   "trials":[{"test_eye_id":7,"learned_8d_retrieval_id":3}, ...]
 * }
 *
 * Run: node tests/aurora_039_visual_to_neural_bridge.mjs private_fixture.json
 *
 * All folds are chronological: a snapshot must be trained before the tested
 * eye frame; each fold's bridge learns from *prior* eye/neural pairs only.
 * Uses ridge regression of up to 8 latent dims to 128 native channel values,
 * lambda=1 fixed BEFORE tests. 4096 shuffled train-pair controls.
 * No production model promotion, no neural/motor/autobiographical mutation,
 * no pretrained model, no scripted agent actions.
 */
import {readFileSync} from 'node:fs';
const filename=process.argv[2];
if (!filename) {console.error('Usage: node tests/aurora_039_visual_to_neural_bridge.mjs private_fixture.json');process.exit(2);}
const input=JSON.parse(readFileSync(filename,'utf8'));
const {frames,models,neural,trials}=input;
if(![frames,models,neural,trials].every(Array.isArray))throw Error('Missing fixture arrays');
for(const o of frames)if(!Number.isInteger(o.id)||o.x?.length!==48||o.x.some(x=>!Number.isFinite(x)))throw Error('Invalid compact eye sample');
for(const o of models)if(!Number.isInteger(o.trained_to)||o.rank<1||o.rank>8||o.mu?.length!==48||o.w?.length!==384)throw Error('Invalid model snapshot');
for(const o of neural)if(!Number.isInteger(o.id)||o.y?.length!==128||o.y.some(v=>!Number.isFinite(v)))throw Error('Invalid 128D neural record');
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const rmse=(a,b)=>Math.sqrt(a.reduce((s,v,i)=>s+(v-b[i])**2,0)/a.length);
function mulberry32(seed){let x=seed>>>0;return()=>{x+=0x6D2B79F5;let y=x;y=Math.imul(y^(y>>>15),y|1);y^=y+Math.imul(y^(y>>>7),y|61);return((y^(y>>>14))>>>0)/4294967296;};}
function fitBridge(train,test,m,lambda=1){
 const d=m.rank;
 const encode=x=>Array.from({length:d},(_,k)=>dot(x.map((v,j)=>v-m.mu[j]),m.w.slice(k*48,(k+1)*48)));
 const xs=train.map(o=>encode(o.x));
 const meanX=Array.from({length:d},(_,j)=>xs.reduce((s,x)=>s+x[j],0)/xs.length);
 const centered=xs.map(x=>x.map((v,j)=>v-meanX[j]));
 const targetX=encode(test.x).map((v,j)=>v-meanX[j]);
 // Gauss-Jordan solve of (X'X + lambda I)^-1; only d <= 8.
 const A=Array.from({length:d},(_,i)=>Array.from({length:2*d},(_,j)=>j===i?lambda:j===d+i?1:0));
 for(const x of centered)for(let i=0;i<d;i++)for(let j=0;j<d;j++)A[i][j]+=x[i]*x[j];
 for(let i=0;i<d;i++){
   const pivot=A[i][i];if(!Number.isFinite(pivot)||Math.abs(pivot)<1e-12)throw Error('Singular bridge');
   for(let j=0;j<2*d;j++)A[i][j]/=pivot;
   for(let k=0;k<d;k++){if(k===i)continue;const w=A[k][i];for(let j=0;j<2*d;j++)A[k][j]-=w*A[i][j];}
 }
 const invTarget=Array.from({length:d},(_,j)=>targetX.reduce((s,v,i)=>s+v*A[i][d+j],0));
 return centered.map(x=>dot(x,invTarget));
}
function predict(ys,coefficients){
 const mean=Array.from({length:128},(_,i)=>ys.reduce((s,y)=>s+y[i],0)/ys.length);
 return mean.map((v,i)=>v+coefficients.reduce((s,c,j)=>s+c*(ys[j][i]-v),0));
}
const evidence={experiment:'039',original_agent:'one_original_Aurora',fixed_ridge_lambda:1,
  trainable_bridge_parameter_budget:8*128,
  no_pretrained_model:true,not_in_live_controller:true,not_in_live_language:true,
  method:'strict chronological frozen visual encoding + prior-only ridge fit; shuffled visual/neural training pair controls',
  regions:[]};
for(const region of ['visual','spatial','hippocampus','executive']){
 const pairs=frames.flatMap(x=>{const n=neural.find(o=>o.id===x.id&&o.region===region);return n?[{id:x.id,x:x.x,y:n.y}]:[];});
 const folds=[];
 for(const trial of trials){
  const target=pairs.find(o=>o.id===trial.test_eye_id);
  if(!target)continue;
  const model=models.filter(m=>m.trained_to<target.id).sort((a,b)=>a.trained_to-b.trained_to).at(-1);
  if(!model)continue;
  const train=pairs.filter(o=>o.id<target.id);
  if(train.length<4)continue;
  const coefficients=fitBridge(train,target,model,1);
  const ys=train.map(o=>o.y);
  const baseline=predict(ys,Array(coefficients.length).fill(0));
  const recalled=train.find(o=>o.id===trial.learned_8d_retrieval_id);
  if(!recalled)throw Error('Missing retrieved prior record '+target.id);
  folds.push({target_eye:target.id,weights_frozen_through:model.trained_to,
      original_training_samples:train.length,ys,coefficients,
      target_neural:target.y,
      bridge_rmse:rmse(target.y,predict(ys,coefficients)),
      mean_baseline_rmse:rmse(target.y,baseline),
      retrieved_episode_rmse:rmse(target.y,recalled.y)});
 }
 if(!folds.length){evidence.regions.push({region,status:'no_eligible_folds'});continue;}
 const avg=key=>folds.reduce((s,o)=>s+o[key],0)/folds.length;
 const observed=avg('bridge_rmse');
 const random=mulberry32(0xA039);
 let shuffleMean=0,asGood=0;
 const permutationSamples=4096;
 for(let i=0;i<permutationSamples;i++){
   let total=0;
   for(const f of folds){
     const ix=f.ys.map((_,j)=>j);
     for(let j=ix.length-1;j>=1;j--){const k=Math.floor(random()*(j+1));[ix[j],ix[k]]=[ix[k],ix[j]];}
     total+=rmse(f.target_neural,predict(ix.map(j=>f.ys[j]),f.coefficients));
   }
   const err=total/folds.length;shuffleMean+=err;
   if(err<=observed+1e-12)asGood++;
 }
 evidence.regions.push({region,chronological_test_images:folds.length,
     training_observation_counts:folds.map(f=>f.original_training_samples),
     learned_bridge_rmse:observed,
     historical_mean_rmse:avg('mean_baseline_rmse'),
     recalled_episode_rmse:avg('retrieved_episode_rmse'),
     wins_against_historical_mean:folds.filter(f=>f.bridge_rmse<f.mean_baseline_rmse).length,
     shuffled_baseline_avg_rmse:shuffleMean/permutationSamples,
     shuffled_trials:permutationSamples,
     shuffled_trials_as_good_or_better:asGood,
     exploratory_randomization_tail:(asGood+1)/(permutationSamples+1),
     accepted_for_live_promotion:false});
}
console.log(JSON.stringify(evidence,null,2));
