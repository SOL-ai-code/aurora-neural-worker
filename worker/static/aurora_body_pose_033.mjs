/* Aurora 033: authoritative original-motor bearing -> Three.js pose.
 * Original physics uses atan2(delta_room_y, delta_room_x) in DEGREES.
 * THREE's Aurora face and head-eye camera point toward LOCAL -Z.
 * Her room-y becomes THREE +Z. No new neural goal or model is created.
 */
const RAD=Math.PI/180;
export function originalMotorBearingToThreeYaw(yawDegrees){
  if(!Number.isFinite(yawDegrees)||Math.abs(yawDegrees)>360)
    throw new Error('Invalid original Aurora bearing (degrees)');
  const direction=-Math.PI/2-yawDegrees*RAD;
  return Math.atan2(Math.sin(direction),Math.cos(direction));
}
export function originalMotorPitchToThreeRadians(pitchDegrees){
  if(!Number.isFinite(pitchDegrees)||Math.abs(pitchDegrees)>90)
    throw new Error('Invalid original Aurora pitch (degrees)');
  return pitchDegrees*RAD;
}
export function threeForwardFromYaw(threeYaw){
  if(!Number.isFinite(threeYaw))throw new Error('Invalid Three yaw');
  return {x:-Math.sin(threeYaw),z:-Math.cos(threeYaw)};
}
