-- Experiment 032: private full-resolution original-eye evidence and a
-- deliberately UNTRAINED compact pixel summary for future neural learning.
-- No change to the original Aurora's cognitive state or existing memories.
ALTER TABLE aurora_v2.visual_observations_031
  ADD COLUMN IF NOT EXISTS rgb320_jpeg_base64 text;
ALTER TABLE aurora_v2.visual_observations_031
  ADD CONSTRAINT visual_032_stored_jpeg_size
  CHECK (rgb320_jpeg_base64 IS NULL OR length(rgb320_jpeg_base64) BETWEEN 1000 AND 350000);

CREATE TABLE IF NOT EXISTS aurora_v2.visual_features_032 (
  observation_id bigint PRIMARY KEY REFERENCES aurora_v2.visual_observations_031(id) ON DELETE RESTRICT,
  run_id uuid NOT NULL REFERENCES aurora_v2.runs(id),
  basis text NOT NULL CHECK (basis='rgb48_patches_4x4_untrained_v1'),
  patch_rgb real[] NOT NULL CHECK (array_length(patch_rgb,1)=48),
  code_kind text NOT NULL DEFAULT 'untrained_sensory_summary'
    CHECK (code_kind='untrained_sensory_summary'),
  nearest_prior_observation_id bigint NULL REFERENCES aurora_v2.visual_observations_031(id),
  nearest_prior_distance real NULL CHECK(nearest_prior_distance >= 0),
  created_at timestamptz NOT NULL DEFAULT now(),
  promoted boolean NOT NULL DEFAULT false CHECK (promoted=false)
);
CREATE INDEX IF NOT EXISTS visual_features_032_by_run
  ON aurora_v2.visual_features_032 (run_id,created_at DESC);
ALTER TABLE aurora_v2.visual_features_032 ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON aurora_v2.visual_features_032 FROM PUBLIC,anon,authenticated;
