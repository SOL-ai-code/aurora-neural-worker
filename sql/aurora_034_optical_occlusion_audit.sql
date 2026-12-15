ALTER TABLE aurora_v2.visual_attention_events_034
 ADD COLUMN IF NOT EXISTS target_center_unobstructed boolean NULL;
COMMENT ON COLUMN aurora_v2.visual_attention_events_034.target_center_unobstructed
 IS 'Real Three.js eye raycast; NULL means not evaluated. Never treat as neural recognition.';