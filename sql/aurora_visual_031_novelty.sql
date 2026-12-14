ALTER TABLE aurora_v2.visual_observations_031
  ADD COLUMN IF NOT EXISTS image_phash_64 char(16);
ALTER TABLE aurora_v2.visual_observations_031
  ADD CONSTRAINT visual_031_phash_valid CHECK (image_phash_64 IS NULL OR image_phash_64 ~ '^[0-9a-f]{16}$');