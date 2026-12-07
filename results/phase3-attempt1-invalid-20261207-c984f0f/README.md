# Phase 3 counted attempt 1 (2026-12-07, c984f0f): INVALID, kept as a record

Strict G2, bf16 G1, bf16 G2 and B5 from the first counted pass. `scripts/measurement.py` marked each
"dirty Git checkout": the runbook left each finished run's `results/<id>/` untracked in the repo, so
every run after the first started dirty. No workload numbers are taken from these. Strict G1 of the
same pass was valid and is `results/b1batch-strict-g1-20261207-c984f0f`. The reruns are the `-a2` runs.
