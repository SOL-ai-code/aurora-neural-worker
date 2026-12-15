/**
 * Aurora Experiment 040: authentic original 3-D eye-pose -> next RGB residual.
 * This is a sealed, one-original-Aurora lab test. It uses NO pretrained LLM,
 * artificial motor actions, object-name labels or live controller changes.
 *
 * PRIVATE FIXTURE (NEVER COMMIT):
 * {"frames":[{"id":9,"pose":{"x":0,"z":0,"yaw":0,
 *     "eye_x":0,"eye_y":1,"eye_z":0,"forward_x":1,
 *     "forward_y":0,"forward_z":0,"head_pitch":0},
 *     "rgb":[48 finite numbers]}, ... ]}
 *
 * Use only six genuine original-articulated-head-eye frames, chronological.
 * Data: six 3-D eye camera poses, five transitions.
 * Train ridge 7x48 eye-pose residual (lambda=1) on earlier transitions only,
 * evaluate the final three in walk-forward order.
 * Compare against unchanged frame, prior mean motion residual and smaller
 * body-only ridge baseline. Exhaustively shuffle actual training motions
 * against visual outcomes (2! * 3! * 4! = 288 exact control assignments).
 *
 * IMPORTANT: 'observed' head-eye pose is measured AFTER movement. This does
 * not demonstrate pre-action future-image prediction or causal semantics.
 *
 * Run: node tests/aurora_040_optical_pose_prediction.mjs private_eye_frames.json
 */
import {readFileSync} from 'node:fs';
const path=process.argv[2];
if(!path){console.error('Usage: node tests/aurora_040_optical_pose_prediction.mjs private_eye_frames.json');process.exit(2);}
const source=JSON.parse(readFileSync(path,'utf8'));
const data=source.frames?.slice(0,6);
if(data?.length!==6)throw Error('Experiment 040 initial cohort requires six genuine optical poses');
const required=['x','z','yaw','eye_x','eye_y','eye_z','forward_x','forward_y','forward_z','head_pitch'];
for(const f of data){if(!Number.isInteger(f.id)||f.rgb?.length!==48||f.rgb.some(v=>!Number.isFinite(v)))throw Error('Invalid RGB48 original eye frame');
 for(const k of required)if(typeof f.pose?.[k]!=='number'||!Number.isFinite(f.pose[k]))throw Error('Missing verified optical '+k);}
for(let i=1;i<6;i++)if(data[i].id<=data[i-1].id)throw Error('Capture order must increase');
const transitions=data.slice(1).map((o,i)=>{const prev=data[i],a=prev.pose,b=o.pose;
 const yaw=Math.atan2(Math.sin(b.yaw-a.yaw),Math.cos(b.yaw-a.yaw));
 return {previous_id:prev.id,target_id:o.id,previous:prev.rgb,next:o.rgb,
   actual_residual:o.rgb.map((v,j)=>v-prev.rgb[j]),
   optical:[b.eye_x-a.eye_x,b.eye_y-a.eye_y,b.eye_z-a.eye_z,
      b.forward_x-a.forward_x,b.forward_y-a.forward_y,
      b.forward_z-a.forward_z,b.head_pitch-a.head_pitch],
   body:[b.x-a.x,b.z-a.z,Math.sin(yaw),1-Math.cos(yaw)]};
});
const mse=(a,b)=>a.reduce((s,v,i)=>s+(v-b[i])**2,0)/a.length;
function ridge(trainX,trainY,testX,previous,lambda=1){
 const d=testX.length,m=previous.length;
 const A=Array.from({length:d},(_,i)=>Array.from({length:d+m},(_,j)=>j===i?lambda:0));
 for(let k=0;k<trainX.length;k++){const x=trainX[k],y=trainY[k];
  for(let i=0;i<d;i++){for(let j=0;j<d;j++)A[i][j]+=x[i]*x[j];
    for(let j=0;j<m;j++)A[i][d+j]+=x[i]*y[j];}}
 for(let i=0;i<d;i++){const pv=A[i][i];if(!Number.isFinite(pv)||pv<1e-10)throw Error('Invalid ridge normal equations');
   for(let j=i;j<d+m;j++)A[i][j]/=pv;
   for(let k=0;k<d;k++){if(i===k)continue;const coefficient=A[k][i];
      for(let j=i;j<d+m;j++)A[k][j]-=coefficient*A[i][j];}}
 return previous.map((v,j)=>v+testX.reduce((s,x,i)=>s+x*A[i][d+j],0));
}
function perms(values){if(values.length===1)return [values];
 return values.flatMap((x,i)=>perms([...values.slice(0,i),...values.slice(i+1)]).map(y=>[x,...y]));}
const folds=[];
for(let i=2;i<transitions.length;i++){
 const train=transitions.slice(0,i),t=transitions[i],trainOptical=train.map(x=>x.optical),trainBody=train.map(x=>x.body),trainResidual=train.map(x=>x.actual_residual);
 const predictedOptical=ridge(trainOptical,trainResidual,t.optical,t.previous);
 const predictedBody=ridge(trainBody,trainResidual,t.body,t.previous);
 const pastMeanResidual=Array.from({length:48},(_,j)=>train.reduce((s,o)=>s+o.actual_residual[j],0)/train.length);
 const meanPrior=t.previous.map((v,j)=>v+pastMeanResidual[j]);
 const permutations=perms(train.map((_,j)=>j)).map(order=>({
   order,
   loss:mse(t.next,ridge(order.map(k=>trainOptical[k]),trainResidual,t.optical,t.previous))
 }));
 folds.push({
  target_eye_id:t.target_id,train_transitions:train.length,
  optical:mse(t.next,predictedOptical),body:mse(t.next,predictedBody),
  still:mse(t.next,t.previous),mean_delta:mse(t.next,meanPrior),
  permutations:permutations.map(p=>p.loss)
 });
}
const avg=key=>folds.reduce((s,f)=>s+f[key],0)/folds.length;
let better=0,permutations=0,randomAvg=0;
for(const a of folds[0].permutations)for(const b of folds[1].permutations)
 for(const c of folds[2].permutations){
  const alternative=(a+b+c)/3;randomAvg+=alternative;permutations++;
  if(alternative<=avg('optical')+1e-12)better++;
 }
const evidence={
 experiment:'040',original_aurora:'one continuous agent',
 original_full_eye_frames:data.map(f=>f.id),
 after_movement_pose_conditioning:true,pre_action_prediction_proven:false,
 model:'7x48 trainable ridge optical residual',trainable_weights:336,ridge_lambda:1,
 optical_pose_from_real_camera:true,train_folds:folds.map(({permutations:_,...f})=>f),
 mean_optical_mse:avg('optical'),mean_body_only_mse:avg('body'),
 mean_still_frame_mse:avg('still'),mean_prior_delta_mse:avg('mean_delta'),
 optical_wins_vs_still:folds.filter(f=>f.optical<f.still).length,
 optical_wins_vs_body:folds.filter(f=>f.optical<f.body).length,
 exact_shuffled_motion_assignments:permutations,
 exact_shuffles_as_good_or_better:better,
 exact_shuffled_baseline_mean_mse:randomAvg/permutations,
 exact_shuffled_tail:better/permutations,
 accepted_for_native_motor_or_language_promotion:false,
 caveat:'Only three strictly chronological holdouts; all motion vectors were measured after the resulting action.'
};
console.log(JSON.stringify(evidence,null,2));
