# B1 mutation testing

Run `scripts/run_mutants.sh --fixture` in a clean checkout with pytest installed.
The fixture uses a deterministic toy decoder and a golden-token gate. It validates
the runner without Bellows' owner modules. The real invocation takes explicit B1
pytest paths or node IDs. For a preregistered GPU invocation, wrap the command
with `scripts/with_gpu_lock.sh` and pass `--gpu`. The unmodified gate must pass
with all cases executed. A patch is killed only by a reported test failure in
the unchanged case set. An unapplied patch, skip, test setup error, crash or
timeout invalidates its outcome and fails the runner. A surviving mutant leaves
the score below 100% and fails the runner.

Once the corresponding Phase 1 owner code has landed, generate separate patches
relative to it. Use an isolated throwaway worktree. Keep real patches directly in
`tests/mutants/` and name them `<n>-<name>.patch`.

| Candidate | What B1 must detect |
|---|---|
| RoPE position shifted after prefill | At least one token mismatch on a clear-margin prompt |
| KV written at the next slot | First divergent token after the bad write |
| Logits selected from the wrong position | An incorrect token on a multi-token prompt |
| EOS omitted or observed one step late | Wrong stream end or missing final EOS ID |
| `max_new_tokens` incremented | A token emitted beyond the registered length |
| BF16 cast inside the FP32 reference | Reference disagreements with the independent oracle |

A surviving real mutant goes to review with its patch and gate output. Keep
the real mutation score with the corresponding B1 result.
