"""Contract tests for src/bellows/scheduler.py (spec: docs/specs/scheduler.md).

No model: a step is simulated by advancing each cache by the tokens it was fed, which is what
forward_batch does to the cache (reserve was already done by the scheduler).
"""

import random

import pytest
from support import require_module

torch = pytest.importorskip("torch")
qwen3 = require_module("bellows.model.qwen3")
allocator = require_module("bellows.kv.allocator")
sched_mod = require_module("bellows.scheduler")

CONFIG = qwen3.Qwen3Config(vocab_size=512, hidden_size=8, intermediate_size=8,
                           num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
                           head_dim=8, rms_norm_eps=1e-6, rope_theta=1e4,
                           max_position_embeddings=4096, tie_word_embeddings=True)


def pool(blocks, block_size=16):
    return allocator.KVPool(CONFIG, blocks, block_size=block_size, dtype=torch.float32,
                            device="cpu")


def seq(arrival, prompt_len, new):
    return sched_mod.Sequence(arrival=arrival, prompt_ids=[1] * prompt_len, max_new_tokens=new)


def run_step(s):
    """Schedule one step and play it: every fed sequence gets one token; finished ones leave."""
    step = s.schedule()
    for q in step.batch:
        q.cache.advance(len(q.to_feed()))
        q.generated.append(7)
        if len(q.generated) == q.max_new_tokens:
            s.finish(q)
    return step


def test_sc1_admits_in_arrival_order_up_to_max_batch():
    s = sched_mod.Scheduler(pool(64), max_batch=3, token_budget=4096)
    for a in (2, 0, 1, 3):
        s.add(seq(a, 5, 4))
    step = s.schedule()
    assert [q.arrival for q in step.prefill] == [0, 1, 2]
    assert step.admit_stop == "batch_full" and [q.arrival for q in s.waiting] == [3]


def test_sc2_strict_fcfs_head_blocks_smaller_followers():
    s = sched_mod.Scheduler(pool(8), max_batch=16, token_budget=4096)
    s.add(seq(0, 16 * 6, 8))        # holds 6 blocks (+1 slot rule needs 7 to admit)
    run_step(s)
    s.add(seq(1, 16 * 2, 8))        # needs 3 with the +1 slot; only 2 free
    s.add(seq(2, 4, 8))             # would fit, but must not overtake arrival 1
    step = s.schedule()
    assert step.prefill == [] and step.admit_stop == "blocks"
    assert [q.arrival for q in s.waiting] == [1, 2]


def test_sc3_prefill_budget_counts_prefill_tokens_only():
    s = sched_mod.Scheduler(pool(64), max_batch=16, token_budget=40)
    for a in range(3):
        s.add(seq(a, 16, 30))
    step = s.schedule()
    assert [q.arrival for q in step.prefill] == [0, 1] and step.admit_stop == "budget"
    assert step.budget_left == 8
    step = run_step(s)  # two decodes (not counted) and arrival 2's prefill
    assert [q.arrival for q in step.prefill] == [2] and len(step.decode) == 2


@pytest.mark.parametrize("blocks,admitted", [(3, False), (4, True)])
def test_sc2_admission_needs_room_for_the_first_generated_token(blocks, admitted):
    """At the boundary: a 32-token prompt fills 2 blocks exactly, and its first generated token
    needs a 3rd, so admission needs 3 free blocks, not 2 (B5 §2: free blocks for tokens + 1)."""
    s = sched_mod.Scheduler(pool(blocks), max_batch=16, token_budget=4096)
    s.add(seq(0, 15, 40))           # 1 block; its first decodes stay inside it
    run_step(s)
    s.add(seq(1, 32, 8))
    step = s.schedule()
    assert step.snapshot["free_blocks"] == blocks - 1
    assert [q.arrival for q in step.prefill] == ([1] if admitted else [])
    assert step.admit_stop == ("empty" if admitted else "blocks")


def test_sc3_decodes_do_not_spend_the_prefill_budget():
    """At the boundary: the head's prompt equals the whole budget while another sequence decodes
    in the same step; it is admitted with nothing left."""
    s = sched_mod.Scheduler(pool(64), max_batch=16, token_budget=16)
    s.add(seq(0, 16, 30))
    run_step(s)
    s.add(seq(1, 16, 30))
    step = s.schedule()
    assert [q.arrival for q in step.decode] == [0]
    assert [q.arrival for q in step.prefill] == [1] and step.budget_left == 0


def test_sc4_newest_running_is_the_victim_and_requeued_by_arrival():
    s = sched_mod.Scheduler(pool(4), max_batch=16, token_budget=4096)
    for a in range(3):
        s.add(seq(a, 15, 40))      # 1 block each; the 2nd decode (position 16) needs a 2nd
    step = run_step(s)
    assert [q.arrival for q in step.prefill] == [0, 1, 2]
    run_step(s)                    # position 15 still fits the first block
    step = run_step(s)             # 1 free block, three need one: 0 gets it, 2 is the victim
    assert [q.arrival for q in step.preempted] == [2]
    assert [q.arrival for q in step.decode] == [0, 1]
    assert step.prefill == [] and step.admit_stop == "preempted"
    victim = s.waiting[0]
    assert victim.arrival == 2 and victim.cache is None and victim.generated == [7, 7]
    assert victim.to_feed() == [1] * 15 + [7, 7]   # recompute: prompt + streamed


def test_sc5_visited_sequence_can_be_its_own_victim():
    s = sched_mod.Scheduler(pool(3), max_batch=16, token_budget=4096)
    s.add(seq(0, 32, 40))          # 2 blocks
    s.add(seq(1, 15, 40))          # 1 block
    run_step(s)
    step = s.schedule()            # 0 needs block 3 → preempt newest (1); 1 is not decoded
    assert [q.arrival for q in step.preempted] == [1]
    assert [q.arrival for q in step.decode] == [0]


def test_sc6_check_refuses_what_could_never_fit():
    s = sched_mod.Scheduler(pool(4), max_batch=16, token_budget=100)
    with pytest.raises(ValueError, match="blocks"):
        s.check(60, 10)            # 70 tokens = 5 blocks > 4
    s.check(50, 14)
    big = sched_mod.Scheduler(pool(64), max_batch=16, token_budget=100)
    with pytest.raises(ValueError, match="budget"):
        big.check(50, 51)


def simulate(seed):
    """B5 §2's progress argument, exercised: random sizes, arrivals during the run, a pool much
    smaller than the demand. Every sequence finishes, the pool ends empty, the oldest running
    sequence is never a victim while a younger one runs, and the queue head is never passed over."""
    rng = random.Random(seed)
    p = pool(rng.randint(6, 20), block_size=rng.choice([4, 16]))
    s = sched_mod.Scheduler(p, max_batch=rng.randint(1, 8), token_budget=200)
    todo, arrival, done, preempted = [], 0, [], 0
    for _ in range(rng.randint(5, 40)):
        while True:
            prompt, new = rng.randint(1, 60), rng.randint(1, 60)
            if p.block_size * p.allocator.num_blocks >= prompt + new and prompt + new <= 200:
                break
        todo.append(seq(arrival, prompt, new))
        arrival += 1
    for _ in range(100_000):
        if todo and rng.random() < 0.3:
            s.add(todo.pop(0))
        if not s.has_work():
            if not todo:
                break
            continue
        oldest = s.running[0] if s.running else None
        step = s.schedule()
        preempted += len(step.preempted)
        if oldest is not None and len(s.running) + len(step.preempted) > 1:
            assert oldest not in step.preempted
        # B5 §5's passed-over check, from the at-stop snapshot alone, as the trace check will do.
        st = step.at_stop
        if st["head"] is not None and not step.preempted:
            eligible = (st["running_count"] < s.max_batch and st["head_tokens"] <= st["budget_left"]
                        and s.blocks_for(st["head_tokens"] + 1) <= st["free_blocks"])
            assert not eligible, step.admit_stop
        for victim in step.preempted:
            assert step.released[victim.arrival] >= 1
        admitted = [q.arrival for q in step.prefill]
        assert admitted == step.snapshot["waiting"][:len(admitted)], "a head was overtaken"
        for q in step.batch:
            q.cache.advance(len(q.to_feed()))
            q.generated.append(7)
            if len(q.generated) == q.max_new_tokens:
                s.finish(q)
                done.append(q)
    else:
        pytest.fail("did not drain")
    assert len(done) == arrival and not s.has_work()
    assert p.allocator.num_free == p.allocator.num_blocks
    return preempted


@pytest.mark.parametrize("seed", range(20))
def test_sc7_random_load_always_finishes_and_never_preempts_the_oldest(seed):
    simulate(seed)


def test_sc8_random_load_exercised_preemption():
    """sc7 means little if its loads never preempt: most seeds must."""
    counts = [simulate(seed) for seed in range(20)]
    assert sum(1 for n in counts if n > 0) >= 10, counts


def test_sc9_static_admits_only_into_an_empty_batch():
    """4.2 baseline: nothing joins a batch until all of it has finished; FCFS order is kept."""
    s = sched_mod.Scheduler(pool(64), max_batch=3, token_budget=4096, static=True)
    s.add(seq(0, 5, 2))
    s.add(seq(1, 5, 4))
    first = run_step(s)
    assert [q.arrival for q in first.prefill] == [0, 1]
    s.add(seq(2, 5, 1))
    s.add(seq(3, 5, 1))
    for _ in range(3):              # arrival 0 finishes after 2 tokens, arrival 1 after 4
        step = run_step(s)
        assert step.prefill == [] and step.admit_stop == "static"
    assert s.running == [] and [q.arrival for q in s.waiting] == [2, 3]
    step = run_step(s)              # the batch drained: the next one forms in a single step
    assert [q.arrival for q in step.prefill] == [2, 3]
    assert not s.has_work()


@pytest.mark.parametrize("seed", range(5))
def test_sc10_static_random_loads_all_finish(seed):
    rng = random.Random(seed)
    s = sched_mod.Scheduler(pool(12, block_size=4), max_batch=4, token_budget=64, static=True)
    for a in range(20):
        s.add(seq(a, rng.randint(1, 12), rng.randint(1, 10)))
    for _ in range(2000):
        if not s.has_work():
            break
        was_running = bool(s.running)
        step = run_step(s)
        if was_running and not step.preempted:
            assert step.prefill == []
    assert not s.has_work() and s.pool.allocator.num_free == 12
