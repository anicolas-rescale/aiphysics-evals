# Plate-with-hole BYOM pilot submission

## What this is

A **user-facing** model package for the AIPhysics sandboxed eval pipeline.

It is **not** a native Rescale `*_local_inference.tgz` (TST / DoMINO / MGN / Transolver).
It follows the Bring Your Own Model contract: a Python package with
exactly one `RescaleCustomModel` subclass.

## Contents

| Path | Purpose |
|------|---------|
| `submission.json` | Flags `benchmarkId` so our eval runner knows which **private holdout** to pull from S3 |
| `plugin/__init__.py` | `PlateHoleAnalyticalByom`, Peterson Kt analytical surrogate |
| `plugin/coeffs.json` | Polynomial coefficients (same as site analytical baseline) |
| `requirements.txt` | Extra pip deps for *this* model (none beyond eval runner for this pilot) |
| `README.md` | This file |

## What the model does

Given `hole_diameter` (mm) and a mesh, it predicts:

- globals: `max_von_mises_mpa`, `stress_concentration_factor`
- point field: `S_Mises_pred` (constant field = peak, enough to exercise nodal scoring)

This is a **pipeline smoke model**, not a competitive ML surrogate.

## What you do *not* include

Eval / scoring code. The judge lives in a **separate** `aiphysics-eval-runner`
archive that Rescale attaches to the job. You only ship the contestant.
