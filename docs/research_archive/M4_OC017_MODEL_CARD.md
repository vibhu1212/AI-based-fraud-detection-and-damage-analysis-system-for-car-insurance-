# M4 OC-017 research checkpoint

Status: archived research candidate, **not selected for production inference**.

## Artifact

- File: `backend/models/m4_sixclass_oc017_best.pt`
- Architecture: Ultralytics YOLO11s-seg
- Experiment: OC-017
- SHA-256: `fae0b777bed5614c32e518c29633917b3f78a4b42856151e5f5e641ea00b0524`
- Input size used for validation: 736
- Classes: broken-part, dent, light-damage, major-damage, surface-damage,
  windscreen-damage
- Owner authorized submission of project-trained weights on 2026-12-20.
  Upstream framework and source-dataset terms still require institutional
  review.

## Validation evidence

Validation only, not held-out test data. The box split contained 940 images;
native polygon-mask evaluation contained 646 images. No test split was used.

| Metric | Result |
|---|---:|
| Box precision | 0.3173 |
| Box recall | 0.2793 |
| Box mAP50 | 0.2151 |
| Box mAP50–95 | 0.1126 |
| Native-mask mAP50 | 0.1274 |
| Native-mask mAP50–95 | 0.0447 |

The mask proxy score uses rectangle ground truth for box-only sources and is
not an acceptance metric. Full metric output is in
`M4_OC017_validation_metrics.json`.

## Production selection

This checkpoint is not enabled in the production clone. The runtime currently
prefers the registered six-class interim demo checkpoint. OC-017 did not meet
the recorded 75% target and has no independent test-set validation. Do not
promote it based on this archive entry alone. The source training dataset,
original run directory, and environment are intentionally not included.
