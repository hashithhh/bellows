# Reproduce a Bellows result

## Check the result writer on CPU

Use uv 0.13.7, a repository containing this checklist, and the commit you
intend to reproduce. `BELLOWS_REPOSITORY` can be a local Git repository path
or a clone URL. Set `BELLOWS_COMMIT` to the full source SHA.

```sh
git clone "$BELLOWS_REPOSITORY" bellows-repro
cd bellows-repro
git switch --detach "$BELLOWS_COMMIT"
uv sync --locked --python 3.12.16 --extra cpu --group test
bash scripts/check_fixture_result.sh
```

The final command uses the production summary writer with fixed synthetic
inputs and metadata. It regenerates `samples.jsonl` and `summary.json` in a
new temporary directory, then compares both with `results/fixtures/x1/`.
Both files must match byte-for-byte. The synthetic fixture carries
`"valid": false` and requires no GPU or model downloads.

## Reproduce a counted result

1. Start from the result's `git_sha`. Confirm `git_dirty` was false and your
   checkout is clean. Read the method at `preregistration_sha` and verify its
   contents before running. Use its workload, concurrency, warm-up, N,
   statistic, validity rules and kill threshold. Check the required B1 tier
   and mutation score on the same source and execution path.
2. Match the locked interpreter, Torch and CUDA build, driver, GPU, model
   revision, tokenizer and weights hashes, dtype and execution flags. Use the
   separate locked vLLM environment wherever the method calls for it.
3. Connect AC and check that `nvidia-powerd` is inactive and the enforced GPU
   limit holds at the registered value. Use the recorded workload command
   through `scripts/with_gpu_lock.sh` and `scripts/measurement.py`. Use a
   fresh run ID and preserve the lock from initial idle check through server
   shutdown and final capture. Keep the in-run power samples and verify there
   were no unrelated compute processes at the required checks.
4. Inspect the `valid` flag and save the raw request samples, summary JSON,
   logs and `power.csv` together. Record p50 and p95 using the method's sample
   units and clock. Recompute timings from the client SSE frame timestamps or
   the registered CUDA boundaries, as appropriate. Report both raw evidence
   and spread. Keep every invalid attempt with its reason. Repeat only when
   the registered rules permit it and stop if the kill threshold is missed.
