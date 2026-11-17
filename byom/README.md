# Example plugins

A submission is a directory with `submission.json`, `requirements.txt`, and one
plugin package. The eval runner loads that plugin. It does not install a hidden
SDK. If a model needs extra libraries, they go in the submission.

## Smoke plugin

`plate_hole_byom/` and `fixtures/plate-byom-submission/` are the same Peterson
analytical surrogate. They exist so the pipeline can be exercised without a
trained model. `plate-with-hole` is not an open public benchmark.

## Mixing tank plugin

`mixingtank_rom/` shows the upload layout for a model that ships its own
weights next to the plugin. Do not put an answer-key file such as
`data/cfd_reference.npz` in the archive.
