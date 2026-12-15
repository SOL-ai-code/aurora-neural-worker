import assert from 'node:assert/strict';
import {originalMotorBearingToThreeYaw,originalMotorPitchToThreeRadians,
  threeForwardFromYaw} from '../worker/static/aurora_body_pose_033.mjs';
const bearings=[-180,-156.0031,-116.5651,-90,-4.07,0,4.07,90,162.2776,180];
for(const bearing of bearings){
  const yaw=originalMotorBearingToThreeYaw(bearing);
  const f=threeForwardFromYaw(yaw);
  const theta=bearing*Math.PI/180;
  assert.ok(Math.abs(f.x-Math.cos(theta))<1e-9,'x mismatch for '+bearing+' deg');
  assert.ok(Math.abs(f.z-Math.sin(theta))<1e-9,'z mismatch for '+bearing+' deg');
  assert.ok(Math.abs(Math.hypot(f.x,f.z)-1)<1e-9);
}
const pose={x:6.86763736658632,y:10.0055840510299};
const target={x:21,y:9};
const recordedOriginalBearing=-4.07;
const expected=Math.atan2(target.y-pose.y,target.x-pose.x);
const heading=originalMotorBearingToThreeYaw(recordedOriginalBearing);
const forward=threeForwardFromYaw(heading);
const delta=Math.hypot(target.x-pose.x,target.y-pose.y);
const direction={x:(target.x-pose.x)/delta,z:(target.y-pose.y)/delta};
assert.ok(Math.abs(expected-recordedOriginalBearing*Math.PI/180)<0.0001);
const dot=forward.x*direction.x+forward.z*direction.z;
assert.ok(dot>0.9999999,'Original gaze target not aligned: '+dot);
assert.equal(originalMotorPitchToThreeRadians(0),0);
assert.ok(Math.abs(originalMotorPitchToThreeRadians(4.0373)-4.0373*Math.PI/180)<1e-12);
for(const invalid of [null,Infinity,NaN,370,-371,'-4.07']){
  assert.throws(()=>originalMotorBearingToThreeYaw(invalid));
}
console.log(JSON.stringify({
  experiment:33,source:'original executed orientation in degrees',
  caseCount:bearings.length,
  recorded_target_bearing_deg:recordedOriginalBearing,
  horizontal_original_target_dot:dot,
  notes:'All face vectors match original motor target; never move the body or inject neural goals.',
  original_aurora_unchanged:true
},null,2));
