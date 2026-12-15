/**
 * Aurora Experiment 037: deterministic untrained 8D projection control.
 *
 * A trusted operator exports compact PRIVATE eye features and model snapshot
 * metadata to a temporary local JSON file. NEVER commit that fixture.
 *
 * Input schema:
 * { "frames": [{"id": 2, "x": [48 finite numbers], "hash": "16-hex"}],
 *   "models": [{"rev": 3, "trained_to": 6, "rank": 4}] }
 *
 * The model snapshots for each test are chosen from before that observation.
 * For each random seed, the random 48-to-8 projection is fixed independently
 * of all observations and tested at each historical active rank.
 *
 * Usage: node tests/aurora_037_random_projection_control.mjs private_fixture.json
 * This does NOT train or mutate Aurora, and does not use an external LLM.
 */
import {readFileSync} from 'node:fs';

const file = process.argv[2];
if (!file) {
  console.error('Usage: node aurora_037_random_projection_control.mjs <private_fixture.json>');
  process.exit(2);
}
const source = JSON.parse(readFileSync(file, 'utf8'));
const frames = source.frames;
const models = source.models;
if (!Array.isArray(frames) || !Array.isArray(models)) throw Error('Expected frames and models');
for (const o of frames) {
  if (!Number.isInteger(o.id) || !Array.isArray(o.x) || o.x.length !== 48 ||
      o.x.some(x => typeof x !== 'number' || !Number.isFinite(x)) ||
      typeof o.hash !== 'string' || !/^[0-9a-f]{16}$/.test(o.hash)) {
    throw Error('Invalid private visual frame; no data processed');
  }
}
const dist2 = (a,b) => a.reduce((s,v,i)=>s+(v-b[i])**2,0);
const hamming = (a,b) => {
  let n=BigInt('0x'+a)^BigInt('0x'+b),bits=0;
  while(n) {n&=n-1n;bits++;}
  return bits;
};
function makeRand(seed) {
  let t=seed>>>0;
  return () => {
    t+=0x6D2B79F5;
    let x=t;
    x=Math.imul(x^(x>>>15),x|1);
    x^=x+Math.imul(x^(x>>>7),x|61);
    return ((x^(x>>>14))>>>0)/4294967296;
  };
}
const trials=[];
for (let seed=1;seed<=128;seed++) {
  const rand=makeRand(seed*1019+37);
  const W=Array.from({length:8},()=>{
    const v=Array.from({length:48},()=>{
      const u=Math.max(1e-9,rand()),phase=rand();
      return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*phase);
    });
    const norm=Math.hypot(...v);
    return v.map(x=>x/norm);
  });
  let agreements=0,totalHashBits=0,n=0;
  for (const current of frames.filter(x=>x.id>=7).sort((a,b)=>a.id-b.id)) {
    const model=models.filter(m=>m.trained_to<current.id)
      .sort((a,b)=>a.trained_to-b.trained_to).at(-1);
    if (!model) continue;
    if (!Number.isInteger(model.rank) || model.rank<1 || model.rank>8)
      throw Error('Invalid historical rank');
    const encode=x=>W.slice(0,model.rank)
      .map(w=>w.reduce((s,v,i)=>s+v*x[i],0));
    const query=encode(current.x);
    const prior=frames.filter(x=>x.id<current.id)
      .map(x=>({id:x.id,hash:x.hash,
        raw:dist2(current.x,x.x),
        random:dist2(query,encode(x.x))}));
    if (!prior.length) continue;
    const nearestRaw=[...prior].sort((a,b)=>a.raw-b.raw || a.id-b.id)[0];
    const nearestRandom=[...prior].sort((a,b)=>a.random-b.random || a.id-b.id)[0];
    agreements+=Number(nearestRaw.id===nearestRandom.id);
    totalHashBits+=hamming(current.hash,nearestRandom.hash);
    n++;
  }
  if (n) trials.push({seed,agreements,mean_phash_bits:totalHashBits/n});
}
const sum=(field)=>trials.reduce((s,x)=>s+x[field],0);
const n=trials.length;
const sortedAgreement=trials.map(x=>x.agreements).sort((a,b)=>a-b);
const sortedHash=trials.map(x=>x.mean_phash_bits).sort((a,b)=>a-b);
console.log(JSON.stringify({
  experiment:'037',method:'untrained Gaussian projection',
  seeds:n,evaluations_per_seed:trials.length?frames.filter(x=>x.id>=7).length:0,
  average_agreement_with_raw:sum('agreements')/n,
  median_agreement_with_raw:sortedAgreement[Math.floor((n-1)/2)],
  perfect_agreement_seed_count:trials.filter(x=>x.agreements===7).length,
  average_perceptual_bit_distance:sum('mean_phash_bits')/n,
  median_perceptual_bit_distance:sortedHash[Math.floor((n-1)/2)],
  no_pretrained_model:true,
  reminder:'This control is exploratory, not proof that learned weights improve recognition.'
},null,2));
