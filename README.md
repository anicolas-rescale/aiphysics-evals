# AI Physics evaluation protocol

This repository is the judge that scores a bring-your-own-model submission
against a holdout. It is the code that runs inside the evaluation job.

A submission contains `submission.json`, `requirements.txt`, and a plugin.
The judge installs the submission's own dependencies, loads the plugin, scores
the holdout, and writes `results/summary.json` plus `results/evaluation/`.

## What is not in this repository

Holdout cases, model weights, cloud credentials, and bucket policies are not
here. `aiphysics_eval/data/mixingtank_train_mean.npy` is the published
training-set mean used by the 4,096-node Mixing Tank rel-L2 definition. The
two full-node packs, `mixingtank-full-mesh-same-steps` and
`mixingtank-full-mesh-dt02`, use the same density score and look for their
own mean files beside it. A missing mean skips rel-L2. It is not a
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

## Docker job

The evaluation workspace runs Docker `latest-rescale-linux8-gpu` on one
Grossular-1 node. The only uploaded input is the submission archive. The job
downloads a tagged archive of this repository and runs `run_eval.sh`.

The job environment supplies:

- `AIPHYSICS_BENCHMARK_ID`
- `AIPHYSICS_HOLDOUT_BUCKET`
- `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_SESSION_TOKEN` when the credentials are temporary
- `AWS_DEFAULT_REGION`

`runner-version.txt` is the protocol revision. The current tag is `v17`:

https://github.com/anicolas-rescale/aiphysics-evals/archive/refs/tags/v17.tar.gz

Tag a new release when scoring changes, and point the job at that tag.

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
