-- Experiment 031: isolated, private evidence from Aurora's original head-mounted RGB camera.
-- This is NOT her autobiographical memory and does not teach her motor system.
CREATE TABLE IF NOT EXISTS aurora_v2.visual_observations_031 (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  run_id uuid NOT NULL REFERENCES aurora_v2.runs(id),
  basis text NOT NULL CHECK (basis='aurora-031-original-rgb-eye-provisional-v1'),
  captured_at timestamptz NOT NULL,
  stored_at timestamptz NOT NULL DEFAULT now(),
  source text NOT NULL CHECK (source='actual_original_threejs_head_eye_camera'),
  eye_pose jsonb NOT NULL,
  scene_sha256 text NOT NULL CHECK(scene_sha256 ~ '^[0-9a-f]{64}$'),
  rgb_jpeg_sha256 text NOT NULL CHECK(rgb_jpeg_sha256 ~ '^[0-9a-f]{64}$'),
  rgb48_png_base64 text NOT NULL CHECK(length(rgb48_png_base64) BETWEEN 100 AND 50000),
  block_count integer NOT NULL CHECK (block_count BETWEEN 18 AND 300),
  observation_kind text NOT NULL DEFAULT 'raw_original_eye',
  review_status text NOT NULL DEFAULT 'provisional_unvalidated',
  neural_feature_basis text NULL,
  promoted boolean NOT NULL DEFAULT false CHECK (promoted=false),
  UNIQUE (run_id,rgb_jpeg_sha256)
);
CREATE INDEX IF NOT EXISTS visual_031_run_recent
  ON aurora_v2.visual_observations_031(run_id,captured_at DESC);
CREATE TABLE IF NOT EXISTS aurora_v2.visual_031_ingest_auth (
  run_id uuid PRIMARY KEY REFERENCES aurora_v2.runs(id),
  secret_hash text NOT NULL CHECK(secret_hash ~ '^[0-9a-f]{64}$'),
  changed_at timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE aurora_v2.visual_observations_031 ENABLE ROW LEVEL SECURITY;
ALTER TABLE aurora_v2.visual_031_ingest_auth ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON aurora_v2.visual_observations_031 FROM PUBLIC, anon, authenticated;
REVOKE ALL ON aurora_v2.visual_031_ingest_auth FROM PUBLIC, anon, authenticated;
