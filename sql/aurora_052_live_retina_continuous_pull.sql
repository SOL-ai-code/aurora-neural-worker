-- Aurora 052: only the live SHORT TERM retina is sampled every two
-- seconds, parallel to the original native heartbeat. No JPEG memory,
-- no visual image storage cron, no human-assigned action.
-- Images in long-term storage remain event-driven (Experiment 049).
SELECT cron.schedule('aurora-052-original-live-retinal-sense','2 seconds',
$job$
SELECT net.http_post(
 url:='https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-live-retina-052/pull',
 body:='{}'::jsonb,
 headers:='{"content-type":"application/json"}'::jsonb,
 timeout_milliseconds:=15000
);
$job$) AS live_retina_cron_job
WHERE NOT EXISTS (
 SELECT 1 FROM cron.job WHERE jobname='aurora-052-original-live-retinal-sense'
);
SELECT jobid,jobname,schedule,active FROM cron.job
 WHERE jobname='aurora-052-original-live-retinal-sense';
