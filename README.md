# AI Physics evaluation protocol

This repository is the judge that scores a bring-your-own-model submission
against a holdout. It is the code that runs inside the evaluation job.

A submission contains `submission.json`, `requirements.txt`, and a plugin.
The judge installs the submission's own dependencies, loads the plugin, scores
the holdout, and writes `results/summary.json` plus `results/evaluation/`.

## What is not in this repository

Holdout cases, model weights, cloud credentials, and bucket policies are not
here. `aiphysics_eval/data/mixingtank_train_mean.npy` is the published
training-set mean used by the Mixing Tank rel-L2 definition. It is not a
holdout case. The runner downloads a holdout only when the job environment sets
`AIPHYSICS_HOLDOUT_BUCKET` and provides credentials that can read that bucket.
Those values are injected by the evaluation workspace when the job starts.
They are not stored in git.

To score against a holdout you already have on disk:

```bash
python3 -m aiphysics_eval \
  --submission path/to/submission \
  --out results \
  --holdout-cache path/to/cache \
  --skip-s3
```

## Pack

```bash
chmod +x pack-archives.sh run_eval.sh
./pack-archives.sh
```

That writes `dist/aiphysics-eval-runner.tgz` and a tiny analytical smoke
submission, `dist/plate-byom-submission.tgz`. `dist/` is gitignored.

## Job shape

The evaluation workspace runs Docker on one GPU node. Both archives are
unpacked into the work directory, then `run_eval.sh` is the entry point.
`runner-version.txt` is the runner revision. Bump it when scoring changes so
a launcher uploads a fresh archive instead of reusing an old file id.

## Checks

```bash
python3 validate_benchmark_eval_coverage.py
python3 -m unittest tests/test_benchmark_eval.py
```

The unit tests need numpy.

## License

Copyright (c) 2026 Rescale, Inc.

This repository is published so the scoring procedure can be read. A reuse
license has not been selected yet.
