# Commit map: SHAs cited before the history rewrite

On 2026-12-10 the history of `main` on GitHub was rewritten: every commit kept its tree, author
and date, and lost its `Co-Authored-By` trailer, so every commit hash changed. Results, the
README, the pre-registrations and the project notes written before then cite the **old** short
hashes (for example `8f6ff55`, the engine commit of every Phase 4 number). This table maps each
old commit to the new one with the identical tree, in order. Checked 2026-12-15: all 221 pairs
have the same tree hash, so the code and data each old hash names are unchanged.

Find a cited hash with `grep <old> docs/commit-map.md`.

| Old | New | Subject |
|---|---|---|
| `c8e5d40` | `77a6c95` | Add Apache-2.0 license, README and .gitignore |
| `8fa0a85` | `e109dbe` | Pin PyTorch CUDA 13.2 for Python 3.12 |
| `df5bfa2` | `f1bf92b` | Pre-register the Phase 1 single-stream baseline |
| `d174886` | `f32a70d` | Add locked measurement tooling and CPU checks |
| `aa7c9c4` | `622aec6` | Require the applicable BF16 gate before a BF16 baseline |
| `00c385d` | `e95a9cb` | Pre-register and validate the local vLLM fit check |
| `65ff96d` | `67bec72` | Use the vLLM 0.34 prefix cache flag |
| `36a8499` | `4542770` | docs+tests: contracts for model/qwen3.py and reference.py (step 1.2) |
| `61d6801` | `193e19e` | Record invalid vLLM smoke attempt with power drift |
| `3c46c79` | `b80b28f` | Validate a detached-worktree B1 mutant runner with CPU fixtures |
| `9567bc5` | `68ce790` | 1.3: specs, contract tests and quiz drafts for engine.py and server.py |
| `044ae3f` | `4a6e11d` | 1.3: a lively fixture for the token-level engine and server tests |
| `ae8a13e` | `72abd83` | 1.2: R2 checks exact prefixes and forbids cache creation; R1 mixed dtypes |
| `6044c0f` | `5b0dbc9` | 1.3: S4 holds the engine mid-stream instead of timing /health |
| `f64e18d` | `0a3d2b7` | Merge branch 'cx/backlog-X1-env-ci' |
| `78838b3` | `f2f73cd` | Guard measurements against Dynamic Boost and check the lock in CI |
| `8468520` | `50be302` | Merge branch 'cc/runner-power-guard' |
| `334eb37` | `6faf16a` | Lock the test dependencies and run CI against the lock (R1) |
| `809e33f` | `39f83ae` | Merge branch 'cc/R1-test-deps' |
| `6bfa3da` | `abed3c8` | Merge branch 'cx/backlog-X3-mutant-runner' |
| `4565e90` | `f35c5e1` | Merge branch 'cx/backlog-X2-vllm-smoke' |
| `897e704` | `a714730` | Runner power guard: watch the sampler's lifecycle, reject unknown powerd state |
| `212b59d` | `5cd6b36` | Merge branch 'cc/runner-power-guard-2' |
| `9058774` | `2cb0077` | Power guard: require sample coverage of the whole workload |
| `d9eba75` | `99bd33a` | Merge branch 'pt/power-guard-coverage' |
| `8bdac56` | `b585978` | Merge branch 'cc/1.2-spec-model-reference' |
| `385dcfc` | `92f7b05` | Merge branch 'cc/1.3-spec-engine-server' |
| `94ebcae` | `476770f` | Draft workload and validity methods for ledger rows B2 to B9 |
| `6fad837` | `c4cf4e7` | Draft profiler and Prometheus methods with a CPU trace fixture |
| `f6fd34c` | `c81a139` | Document and check byte-exact fixture reproduction |
| `37d6312` | `d675cbf` | Power guard: judge coverage on the monotonic clock; recheck powerd at the end |
| `445684b` | `26ea2a2` | Merge branch 'pt/power-guard-monotonic' |
| `41648c0` | `4cc860d` | C3: explainers for the Phase 1 mechanisms (docs/learn) |
| `7858d0f` | `fb79a7a` | C3: correct four explainer claims after review pass 2 |
| `782b63c` | `ac3162f` | docs(prereg): B1 pre-registration draft for sign-off (step 1.0) |
| `67c1abd` | `303c893` | docs(prereg): B1 records torch 2.15 TF32 settings by name |
| `a18b3b5` | `ccca401` | docs(prereg): correct transformers' weight-tying behaviour |
| `f0d207c` | `f6f4534` | docs(prereg): B1 draft answers the review (CHANGES on 6140f5f) |
| `d91f812` | `fd4dd01` | B1 prereg: m_i < ε as ADR-008 words it; ε rounded strictly up |
| `69dc561` | `18992fd` | B1 prereg: allowance coverage counts margins below ε, matching m_i < ε |
| `8ad92ec` | `e1fa52a` | B1 prereg: pin the arithmetic policy, calibration validity, one judge pair |
| `d069ea9` | `1fc5e31` | 1.5 WIP: B1 harness and its self-tests (not ready for review) |
| `eeb968d` | `d7ac53c` | 1.5: B1-strict CPU test through the real engine and server; harness checked |
| `f9f1633` | `3eefcfe` | 1.5: bf16 tier allows m_i < ε (ADR-008), not ≤ |
| `5ddb2bc` | `c66f29f` | 1.5: bound each B1 stream read so a hanging engine fails, not hangs |
| `de4ed75` | `d7c0ebe` | Reference spec: StepScore.all_finite covers the whole logit row (R10) |
| `d2bb1f4` | `e50365c` | 1.5: B1 harness answers review pass 2 |
| `da26ae8` | `b9a475e` | Merge branch 'cx/backlog-X8-reproducibility' |
| `b77a9d8` | `b46b0e5` | Merge branch 'cx/backlog-X6-draft-methods' |
| `22c8578` | `5abed8a` | Merge branch 'cx/backlog-X7-draft-profile-metrics' |
| `4c58b91` | `f0d97f5` | Merge branch 'cc/backlog-C3-explainers' |
| `80e38f3` | `cba99be` | Power guard: judge coverage from observed arrival times; catch a Boost flicker |
| `1c35f70` | `c5a1395` | Merge branch 'pt/power-guard-observed' |
| `6c217f9` | `4826b0f` | B1 prereg: D7 pins the process environment, the setting order and the read-back point |
| `e493e67` | `1ad2fb4` | Register the X4 SSE timing fixture protocol |
| `a8c1c73` | `8641f65` | Validate SSE timing under closed-loop and Poisson load |
| `153356b` | `e705e63` | Type the load generator HTTPX entry points |
| `e81f8cd` | `bb1a705` | Register tighter X4 timing and offered-load checks |
| `8fb7669` | `a980b49` | Reject biased timings and late Poisson arrivals in X4 |
| `3c0652d` | `01bde4f` | 1.5: B1 harness answers review pass 3 |
| `af4d395` | `157cc36` | Power guard: count each sampled row once and keep the observations |
| `76c1376` | `c08ca19` | Merge branch 'pt/power-guard-distinct' |
| `1b41e31` | `15aa138` | Add scoped B1 launch and calibration evidence handoff |
| `536c3c4` | `d8b54a6` | Isolate calibration provenance checks from inherited Git settings |
| `c01c0a7` | `679b269` | Merge branch 'cc/1.0-b1-prereg' at 6c217f9 (review APPROVE) |
| `e9f0d85` | `4805488` | Merge branch 'cx/backlog-X4-sse-load-validation' at 8fb7669 (review APPROVE) |
| `adcc12a` | `5d98e05` | Power guard: take the end row count from the file, not the watcher |
| `65c0f9a` | `8b4d917` | Merge branch 'pt/power-guard-endcount' |
| `0dc6e3d` | `14f2b0e` | Preregister X5 hardware characterization at 60 W |
| `6872255` | `c645f65` | Capture X5 thermals, paired timings and BF16 load footprint |
| `32c729a` | `cc91de9` | 1.5: B1 harness answers review pass 4 |
| `d4b7bd7` | `519eb92` | Record valid X5 characterization and the 60 W warm-up candidate |
| `b37874e` | `bb46908` | Merge branch 'cx/backlog-X5-hardware-60w' at d4b7bd7 (Integrator review: prereg 0dc6e3d before run 6872255, valid, clean tree, 60 W, AC, no other GPU process) |
| `4af1fc9` | `23cf7b7` | Merge branch 'cc/1.5-b1-harness' at 32c729a (answers review pass 4; Integrator: CPU suite, lint, mutants) |
| `e06d088` | `e9c410e` | Merge cx/R3-calibration-launch at 536c3c4 into pt/R3 for integrator fixes |
| `4a99968` | `5c9a3b4` | R3: answer review CHANGES on 536c3c4; freeze the load client's heap |
| `ac1abbf` | `d4eb9ed` | Merge branch 'pt/R3-calibration-launch' (R3 at 536c3c4 plus integrator fixes for review CHANGES; Integrator-authored, no second-agent review: lint, 237 passed/5 skipped x3, mutants 3/3) |
| `4d1b2bc` | `2757d9d` | D1 (pending sign-off): B1 prompt files and their guard test |
| `785a95e` | `d0e8e30` | B1 calibration script (§6) naming backend B = mem_efficient (pending sign-off) |
| `46ea0df` | `cc5dfe1` | R3: a parent outside pytest can finish a party |
| `e4a3613` | `20e401c` | Merge pt/1.0-registration into pt/1.0-calibration |
| `e907051` | `b02bd5c` | Merge main into pt/1.0-registration |
| `76107fd` | `94aa2c6` | Merge branch 'pt/R3-harness-path' (launcher fix found by the first GPU probe launch; Integrator-authored: lint, 239 passed/5 skipped, mutants 3/3) |
| `9f041a4` | `6c64e38` | B1 D7 item 5 feasibility probe: mem_efficient runs every calibration batch |
| `d0c9968` | `9001098` | Calibration: stream bf16 candidates to disk one batch size at a time |
| `633ad59` | `8b933ad` | B1 GPU driver: E, R and O as sequential D7 parties, verdict from the harness |
| `8c03c67` | `5461ada` | 1.4 baseline client driver (per the draft bench/prereg/1.4.md) |
| `a8ba48c` | `213a51b` | B1 registered: D1–D7 signed as recommended (Hashith, 2026-12-05 20:16 IST) |
| `6ecdece` | `c126cb4` | Merge branch 'pt/1.0-registration': B1 registered (D1–D7 signed 2026-12-05 20:16 IST) |
| `0a1c37f` | `0afd8d3` | Merge cx/1.0-baseline-prereg at aa7c9c4 |
| `34fc475` | `ceadd6a` | 1.4 pre-registration: the signed retry rule replaces 'no repeat attempt' |
| `f6390c4` | `95454ac` | Merge branch 'pt/1.4-prereg': 1.4 baseline method with the signed retry rule |
| `1bbc14b` | `d7a3ca3` | Merge branch 'pt/1.0-calibration' (Integrator-authored; CPU suite green) |
| `0174fbd` | `c704f2c` | Merge branch 'pt/1.5-b1-gpu' (Integrator-authored; CPU suite green) |
| `782596c` | `490cf00` | Merge branch 'pt/1.4-baseline-driver' (Integrator-authored; CPU suite green) |
| `6fb9257` | `246614d` | Model: Qwen3 forward pass with a contiguous KV cache (draft) |
| `48f7cb6` | `8c383b6` | Reference: no-cache fp32 greedy and score, B1's judge (draft) |
| `eaafe21` | `e4a4de9` | Engine: one thread owns the model, one request at a time (draft) |
| `c7dca09` | `d37e303` | Server: SSE /generate and /health over the engine (draft) |
| `8cd9661` | `dec549c` | Real B1 mutants against the Phase 1 drafts: 8/8 killed by the CPU tier, 1 documented survivor |
| `9486142` | `f1cc628` | Merge branch 'pt/1.2-model-qwen3': Phase 1 owner modules as DRAFTs for Hashith's 1.6 owner check |
| `f13eb32` | `d480b2e` | B1 calibration attempt b1-calibration-20261205: valid, ε = 1.9 (order step 3) |
| `597d375` | `6878b9c` | B1.md: copy ε = 1.9 from the committed calibration result (order step 4) |
| `374d144` | `915361a` | Merge branch 'pt/1.0-calibration-result': B1 calibration result and ε = 1.9 |
| `ea8f364` | `c803a69` | B1-strict launch b1-strict-20261205: invalid before any measurement (kept) |
| `633c5a4` | `729c787` | Merge branch 'pt/1.5-b1-strict': keep the invalid strict launch |
| `5841b2e` | `82925aa` | B1-strict at batch 1 on GPU (b1-strict-20261205-2): PASS, 0 divergences |
| `46cbc14` | `efcf8b4` | Merge branch 'pt/1.5-b1-strict': B1-strict PASS at batch 1 |
| `c01d07c` | `88e3ea4` | B1-bf16 at batch 1 on GPU (b1-bf16-20261205): PASS with ε = 1.9 |
| `a3a4e69` | `e17d8be` | Merge branch 'pt/1.5-b1-strict': B1-bf16 PASS at batch 1 |
| `b6ee03e` | `14c3839` | 1.4 single-stream baseline (baseline-1.4-20261205): valid |
| `98a662a` | `c5348ad` | Merge branch 'pt/1.4-baseline-result': 1.4 baseline |
| `f3d67ee` | `4332bb0` | 2.0: propose B3 and B9 pre-registrations (unsigned) |
| `3aff307` | `2f5ce30` | 2.1: KV pool with fixed 16-token blocks and a free list (draft) |
| `0701061` | `8525234` | Merge branch 'pt/2.1-kv-allocator': 2.1 KV pool and free list (Integrator-authored DRAFT; CPU suite green) |
| `0c80e42` | `bc54677` | 2.2: block table per sequence; attention reads through it (draft) |
| `121033a` | `e2840ce` | Mutants regenerated against the 2.2 code; three paged-path mutants added |
| `cf86a6a` | `4eef570` | Mutant PLAN: 11/11 killed after 2.2 |
| `e4f78c1` | `478d2a7` | Merge branch 'pt/2.2-block-table': 2.2 block table, attention reads through it (Integrator-authored DRAFT; CPU suite green, mutants 11/11) |
| `6038fc8` | `40aa931` | b1_gpu: --kv-blocks serves E through the paged KV pool (Phase 2 B1@1 re-run) |
| `8ebbb91` | `7f6ae24` | Merge branch 'pt/2.2-b1-gpu-paged': B1 GPU driver can serve through the paged pool |
| `a0223a2` | `00b37c3` | B1-strict at batch 1 through the paged path (b1-strict-paged-20261206): PASS, 0 divergences |
| `dcaa7c3` | `310800f` | Merge branch 'pt/2.2-b1-paged-result': B1-strict PASS through the paged path |
| `31613ed` | `2c4ac15` | B1-bf16 at batch 1 through the paged path (b1-bf16-paged-20261206): PASS |
| `d6b6d33` | `e09006e` | Merge branch 'pt/2.2-b1-paged-result': B1-bf16 PASS through the paged path |
| `0473d77` | `f97d810` | Merge branch 'main' into pt/2.0-prereg |
| `31a22d2` | `1ef62c2` | 2.0: register B3 and B9 (D1-D3, D1-D2 as recommended) |
| `cdca0c3` | `f5f69ae` | Merge branch 'pt/2.0-prereg': B3 and B9 registered |
| `4093070` | `3e8f85d` | 2.5 + 2.3: prefix cache with refcounts and LRU eviction of unused cached blocks (draft) |
| `c1206f0` | `4702f00` | Mutants regenerated for 2.5; three prefix-cache mutants added |
| `9dee856` | `f220256` | B3 and B9 drivers; b1_gpu --prefix-cache with per-request hit checks; mutant PLAN 14/14 |
| `3718953` | `0ffba64` | Merge branch 'pt/2.5-prefix-cache': prefix cache + LRU eviction (DRAFT), B3/B9 drivers |
| `0545a5b` | `5c76460` | B1-strict at batch 1 with the prefix cache on (b1-strict-prefix-20261206): PASS |
| `cb15e95` | `5bd8c50` | Merge branch 'pt/2.5-results': B1-strict PASS with the prefix cache |
| `8d9f18c` | `a5541bb` | B1-bf16 at batch 1 with the prefix cache on (b1-bf16-prefix-20261206): PASS |
| `11f01b9` | `d320287` | Merge branch 'pt/2.5-results': B1-bf16 PASS with the prefix cache |
| `97363cb` | `ad23d1c` | b1-bf16-prefix-20261206 is a FAIL, not a PASS: correct the earlier commit message |
| `f7b54fc` | `2e45f00` | Merge branch 'pt/2.5-results': correct b1-bf16-prefix verdict to FAIL |
| `59b3895` | `2788b6d` | B3 (b3-20261206): paged/padded = 2.00x, exactly as predicted; valid |
| `464eac2` | `697675d` | Merge branch 'pt/2.4-b3-result': B3 = 2.00x |
| `44a3e08` | `0932608` | ADR-017 (proposed): post-hoc judge of B1 prefix-run warm streams by R and O |
| `ed42734` | `617b2d0` | ADR-017 evidence: all 39 bf16 cache-hit streams pass E-by-R and E-by-O (exploratory) |
| `efb29ab` | `37d1010` | Merge branch 'pt/adr017-warm-judge': ADR-017 evidence, warm streams pass R/O (exploratory) |
| `bcaad6f` | `8b79985` | 2.3: engine records evictions per request; C9 eviction through the engine; replay tool |
| `93db46e` | `31c54d1` | Merge branch 'pt/2.3-evictions': eviction counter, C9, replay |
| `a492687` | `28d1727` | B1.md: dated amendment for ADR-017 (bf16 warm streams judged by R and O) |
| `c90cb43` | `bf18163` | Merge branch 'pt/adr017-amend': B1.md ADR-017 amendment |
| `2b6b82a` | `f22593a` | B1 bf16 with prefix cache (b1-bf16-prefix-adr017-20261206): PASS under the ADR-017 amendment |
| `c05c7b1` | `e89ec28` | Merge branch 'pt/2.5-b1-adr017': B9 §1 satisfied |
| `f7d3529` | `08d5c84` | B9 (b9-20261206): TTFT off p50 55.2 / p95 56.4 ms, on p50 42.3 / p95 43.0 ms; off/on p50 1.30x |
| `a69ecc0` | `a92481d` | Merge branch 'pt/2.5-b9': B9 result |
| `3222a36` | `25df298` | 3.0: register B1 at batch > 1 (G1 staggered, G2 pressure) and B5 |
| `5dbea2f` | `0cbcd85` | 3.0: answer review of 3222a36 (CHANGES, 9 items) |
| `f7cbe3d` | `a3f7c37` | 3.0: answer re-review of 5dbea2f (CHANGES, items 2-9) |
| `7c7eab4` | `04dc03e` | 3.0: answer round 3 (per-preemption resume evidence; at-stop snapshot) |
| `99694e4` | `e4175af` | 3.0: B5 passed-over check also catches an overtaken head (round 4) |
| `83a2371` | `d108fc1` | Merge branch 'pt/3.0-prereg': register B1 at batch > 1 and B5 (review APPROVE at 99694e4) |
| `1286059` | `23a6bcd` | 3.1-3.3 (DRAFT): continuous-batching scheduler, batch engine, packed forward |
| `baa02c3` | `60031d8` | Mutants: regenerate against the Phase 3 sources; add 16-22 (batch path) |
| `08293df` | `e710db1` | B1 GPU driver: --batch staggered\|all (B1-batch G1/G2), trace coverage + verdict, warm judge for batch runs |
| `5eb5ae6` | `2624842` | Phase 3 (DRAFT): address review of baa02c3 |
| `06786fe` | `4d066ab` | Mutants 23-27: batch EOS/length and the B5 admission rules |
| `f18315a` | `d586a79` | Phase 3 (DRAFT): address review round 2 of 06786fe |
| `80b8f28` | `8d68634` | Mutants: regenerate against round-2 sources; diff only src/ so patches never include each other |
| `4d2889d` | `cd19a82` | Mutants PLAN: Phase 3 run, 26/26 killed at 80b8f28 |
| `fa2fd03` | `c717fba` | Phase 3 (DRAFT): address review round 3 of 80b8f28 |
| `e842bab` | `fefdc43` | Mutants: regenerate against round-3 sources |
| `8004c99` | `71f433e` | Phase 3: fix round-4 findings on the B1-batch and B5 verdicts |
| `df55402` | `ad924be` | Phase 3: fix round-5 findings on the B5 and B1-batch verdicts |
| `2d16bdc` | `965135b` | Phase 3: fix round-6 findings on the B5 and B1-batch verdicts |
| `0586b01` | `2878d41` | Phase 3: fix round-7 findings in the B1-batch finalizer |
| `d97d9e0` | `6cdda7a` | Phase 3: fix round-8 findings in the B1-batch finalizer |
| `5670ac4` | `e71a87a` | Phase 3: mutation evidence needs a completed outcome for every committed mutant |
| `dd4366d` | `f5f354e` | B5 client: time the 180 s from send to EOF only |
| `14d0d35` | `e07793b` | B5 client: take EOF before response cleanup |
| `a7b7b81` | `63bd229` | Merge branch 'pt/3.1-scheduler': Phase 3 scheduler, batch engine, B1-batch and B5 tooling (review APPROVE at 14d0d35) |
| `a1b9401` | `b6e9068` | DRAFT ADR-018: B1-batch amendment text and finalizer support (not for main without Hashith's yes) |
| `9ac1c48` | `7c4e06d` | DRAFT ADR-018: fix review findings (draft never in force, judge required and bound) |
| `755c33b` | `8526d17` | DRAFT ADR-018: fix round-2 findings |
| `9c137dd` | `1fe9499` | DRAFT ADR-018: record the judge's code state before it writes, tracked files only |
| `97265fa` | `8ff9990` | DRAFT ADR-018: judge hashes the bytes it parses and records its software |
| `08ddf6a` | `784b9df` | DRAFT ADR-018: pin torch for both runs; judge rechecks its checkout at the end |
| `08123e2` | `857fd38` | DRAFT ADR-018: each B1 party records its packages; ADR-018 requires the pins for E, R and O |
| `2506f22` | `cdfcb0b` | DRAFT ADR-018: check the judge's own R and O party packages |
| `313fdfe` | `989e2b2` | DRAFT ADR-018: judge checks its inputs before use and after both parties |
| `1e58ecf` | `cf5757c` | DRAFT ADR-018: list judge reasons on an invalid attempt; full judge command in the amendment |
| `6741475` | `ef37851` | DRAFT ADR-018: exact reasons in verdict.json |
| `c13387b` | `f9ab2cf` | 4.1: concurrency sweep harness (bench/sweep.py) |
| `85f333c` | `459a4f4` | 4.2: naive static-batching baseline (scheduler static mode, sweep arm) |
| `ec384fb` | `330a13f` | 4.2: mutant 28 (static mode admits mid-flight) |
| `f0bb6a1` | `bf98d22` | 4.3: B2 paired ratios in the sweep; B4 Poisson driver (bench/b4.py) |
| `bd8edf0` | `549ef1f` | 4.8: Prometheus /metrics endpoint (bellows/metrics.py) |
| `39dfea6` | `a25b14d` | Mutants: regenerate patches against the Phase 4 code; add 29 |
| `d605779` | `b6ff6d0` | 4.5: B6 profiler harness (bench/b6.py) and engine host ranges |
| `6d906dd` | `24eabe2` | 4.7: B8 vLLM client and server launcher (bench/b8.py) |
| `6cea049` | `196edbd` | Mutants: refresh 23-25 context after the 4.5/4.8 batch-engine edits |
| `9cd271e` | `f92817f` | 4.5: wait up to 900 s for the profiler to stop (GPU dry run took >60 s) |
| `e8deef1` | `692818a` | ADR-018 accepted 2026-12-07: date the B1-batch amendment heading |
| `c984f0f` | `bb35185` | Merge branch 'pt/3.4-adr018': ADR-018 accepted 2026-12-07 (review APPROVE at 6741475; acceptance commit is docs only) |
| `d455f69` | `00cf6de` | Phase 3 counted results at c984f0f: B1-batch G1/G2 strict and bf16 PASS, B5 bounded |
| `8a3d0d4` | `7c5a447` | Merge branch 'pt/3.5-counted-results': Phase 3 counted results (data only) |
| `bd976ac` | `4f0e78b` | 4.5: B6 profiles a 32-step steady-state window, not a whole cohort |
| `eb94d8b` | `f5b12f9` | Phase 4 drafts: record Hashith's four decisions (all as recommended) |
| `e35aba9` | `32aef31` | Register B2, B4, B6, B7, B8 (Phase 4); B8 campaign driver |
| `8d7d0d5` | `69233c0` | Merge remote-tracking branch 'origin/main' into project-thread-vx4yst |
| `a6b6131` | `1dd788c` | Phase 4: fix review of PR 3 (12 findings) |
| `43cabf1` | `42a2871` | Phase 4: engine and model half of the review fixes |
| `953e5cf` | `5ddfb18` | Mutant patches: context refresh after the review fixes (no change to any +/- line) |
| `8c32b6b` | `022033d` | Phase 4: fix round 2 (8 findings) |
| `28f57b3` | `d609f75` | Mutant patches regenerated: mutant 1's line moved into the per-request loop (same shift) |
| `647031d` | `cf4c3f7` | Phase 4: fix round 3 (5 findings) |
| `f83d266` | `f386214` | Mutant patches: context refresh (no change to any +/- line) |
| `77de801` | `92ea32e` | B6: save details.json right after the warm-up, before any profiling (round 4) |
| `b3b6d09` | `2ecd7fd` | Merge branch 'project-thread-vx4yst': Phase 4 build (4.1-4.3, 4.5, 4.7, 4.8), B2/B4/B6/B7/B8 registered |
| `1537318` | `2a40f07` | Sweep: free each arm's KV pool before the next (b2-20261207-b3b6d09 ran out of GPU memory) |
| `8f6ff55` | `90d1e4f` | Merge branch 'project-thread-vx4yst': free each sweep arm's KV pool (B2 OOM at b3b6d09) |
| `e3f04f2` | `6e13fff` | Phase 4 counted results at 8f6ff55 (data) and README results |
| `a4c0ab4` | `8cc3004` | README: scope each result's workload, percentiles and environment (review) |
| `c5f2a5d` | `bf5810f` | README: B3/B7 workload and commits, B6 per-metric p50s, B9 single-client, curve TTFT aggregation (round 2) |
| `7c43eec` | `0e2944f` | README: B6 window wording (round 3) |
| `c0d20cb` | `84d2f7c` | Merge branch 'pt/4.4-publish': Phase 4 counted results and README (review APPROVE) |
