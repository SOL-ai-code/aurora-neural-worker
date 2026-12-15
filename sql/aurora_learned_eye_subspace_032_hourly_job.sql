-- Aurora original-eye visual subspace: scheduled evaluation/learning,
-- not a new AI instance, not movement scripts, and no original neural writes.
-- Runs after the existing GitHub eye-capture schedule (:17) has finished.
-- learn_visual_subspace_032 is a no-op when no new authentic observations exist.
SELECT cron.schedule(
  'aurora-original-eye-subspace-032',
  '25 * * * *',
  'select aurora_v2.learn_visual_subspace_032(false);'
);
