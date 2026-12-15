-- Original-eye Experiment 036: score movement-conditioned visual forecast
-- on authentic eye images only, using older observations as the training set.
-- This checks predictions; it does not trigger any new camera or motor move.
-- Runs after existing :17 eye capture, :25 visual memory, :27 neural linking.
SELECT cron.schedule(
  'aurora-original-eye-motion-036',
  '29 * * * *',
  'select aurora_v2.score_original_eye_motion_prediction_036(false);'
);
