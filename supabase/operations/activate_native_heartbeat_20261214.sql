DO $activate$
DECLARE
 v_run uuid := 'bd873088-c812-4392-9098-ba608f3a338a'::uuid;
 v_old_job bigint;
 v_now_job bigint;
 v_backup bigint;
BEGIN
  -- One canonical run only, immutable rollback snapshot of the original settings.
  INSERT INTO aurora_v2.maintenance_repair_backups(run_id,repair_tag,snapshot)
  SELECT id,'aurora_native_qwen_free_heartbeat_2026_12_14',
    jsonb_build_object('before_phase',phase,'before_settings',settings,
                       'before_tick',tick,'before_simulation_seconds',simulation_seconds)
  FROM aurora_v2.runs WHERE id=v_run
  RETURNING id INTO v_backup;
  IF v_backup IS NULL THEN RAISE EXCEPTION 'Canonical Aurora run missing'; END IF;

  SELECT jobid INTO v_old_job FROM cron.job
  WHERE jobname='aurora-v2-queue-recovery' AND active;
  IF v_old_job IS NOT NULL THEN
      PERFORM cron.unschedule(v_old_job);
  END IF;
  -- Prevent any stale 15-minute training or old renderer job from becoming
  -- part of this new neural heartbeat. Existing sleep lifecycle remains.
  UPDATE aurora_v2.runs
  SET phase='awake',
      settings=(settings
         -'qwen_role' -'qwen_target'
         -'repair_pause_reason'
         -'railway_language_stack_target'
         -'railway_renderer_live_version'
         -'railway_renderer_saved_version'
         -'railway_language_stack_status')
        ||jsonb_build_object(
             'native_heartbeat_enabled',true,
             'native_motor_enabled',false,
             'native_heartbeat_version','native_128_executive_v1',
             'native_heartbeat_cadence','one_minute',
             'native_language_model','aurora-022-own-neural-weights',
             'native_visual_model','aurora-025c-own-neural-weights',
             'no_external_language_model',true,
             'language_renderer_available',false,
             'railway_renderer_live',false,
             'railway_renderer_deploy_pending',false,
             'subconscious_motor_enabled',false,
             'legacy_qwen_cognition_path_disabled',true,
             'qwen_cognition_authority',false,
             'qwen_motor_authority',false,
             'language_model_can_originate_thoughts',false,
             'enable_internal_followup_live',false,
             'native_heartbeat_rollback_snapshot_id',v_backup)
  WHERE id=v_run;
  IF NOT FOUND THEN RAISE EXCEPTION 'Canonical Aurora run missing during activation'; END IF;

  SELECT jobid INTO v_now_job FROM cron.job WHERE jobname='aurora-native-heartbeat-v1';
  IF v_now_job IS NOT NULL THEN PERFORM cron.unschedule(v_now_job); END IF;
  PERFORM cron.schedule('aurora-native-heartbeat-v1','* * * * *',
     'select aurora_v2.native_heartbeat_v1(false,true);');
END
$activate$;
SELECT phase,tick,current_world,
 settings->>'native_heartbeat_enabled' as native_heartbeat_enabled,
 settings->>'native_motor_enabled' as native_motor_enabled,
 settings->>'native_language_model' as native_language_model,
 settings->>'native_visual_model' as native_visual_model,
 settings->>'qwen_role' as removed_qwen_role,
 settings->>'qwen_target' as removed_qwen_target,
 settings->>'repair_pause_reason' as repair_pause,
 (select count(*) from cron.job where jobname='aurora-native-heartbeat-v1' and active) as new_heartbeat_jobs,
 (select count(*) from cron.job where jobname='aurora-v2-queue-recovery' and active) as old_recovery_jobs,
 (select count(*) from aurora_v2.maintenance_repair_backups where repair_tag='aurora_native_qwen_free_heartbeat_2026_12_14') as backup_count
FROM aurora_v2.runs WHERE id='bd873088-c812-4392-9098-ba608f3a338a'::uuid;