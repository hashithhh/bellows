"""Regenerate the real B1 mutants (tests/mutants/<n>-<name>.patch) against the Phase 1 modules.

Run from a clean checkout: python scripts/make_mutants.py . tests/mutants
Each mutant is a list of exact (file, old, new) replacements; each old text must occur once. A
mutant listed in SURVIVORS is written to tests/mutants/survivors/, outside the runner's glob,
because the B1 CPU test does not kill it (see tests/mutants/PLAN.md).
"""

import subprocess
import sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
SURVIVORS = {"9-bf16-logits-in-reference"}
Q, E, R = "src/bellows/model/qwen3.py", "src/bellows/engine.py", "src/bellows/reference.py"
P = "src/bellows/kv/block_table.py"
X = "src/bellows/kv/prefix_cache.py"
S, B = "src/bellows/scheduler.py", "src/bellows/batch_engine.py"
C = "src/bellows/model/crucible.py"
MUTANTS = {
 "1-rope-shift-after-prefill": [(Q, "torch.arange(s, s + ids.numel(),", "torch.arange(s + (s > 0), s + (s > 0) + ids.numel(),")],
 "2-kv-next-slot": [(Q, "self.k[layer, :, self.length:self.length + k.shape[1]] = k\n        self.v[layer, :, self.length:self.length + v.shape[1]] = v", "self.k[layer, :, self.length + 1:self.length + 1 + k.shape[1]] = k\n        self.v[layer, :, self.length + 1:self.length + 1 + v.shape[1]] = v")],
 "3-logits-wrong-position": [(Q, "return logits if all_logits else logits[-1:]", "return logits if all_logits else logits[:1]")],
 "4-eos-not-stopping": [(E, "if token in self.eos_ids and not request.ignore_eos:", "if False:")],
 "5-eos-one-late": [(E, "        next_input = request.prompt_ids[len(cache):]\n", "        next_input = request.prompt_ids[len(cache):]\n        late = False\n"),
                    (E, "            if token in self.eos_ids and not request.ignore_eos:\n                return \"eos\"\n",
                        "            if late:\n                return \"eos\"\n            late = token in self.eos_ids and not request.ignore_eos\n")],
 "6-eos-one-early": [(E, "            request.events.put(Token(token))\n            timing[\"tokens\"].append(token)\n            if token in self.eos_ids and not request.ignore_eos:\n                return \"eos\"\n",
                         "            timing[\"tokens\"].append(token)\n            if token in self.eos_ids and not request.ignore_eos:\n                return \"eos\"\n            request.events.put(Token(token))\n")],
 "7-max-new-plus-one": [(E, "for n in range(1, request.max_new_tokens + 1):", "for n in range(1, request.max_new_tokens + 2):"),
                        (E, "if n == request.max_new_tokens:", "if n == request.max_new_tokens + 1:")],
 "8-bf16-autocast-in-reference": [(R, "    return model(torch.tensor(list(ids), dtype=torch.long, device=device_of(model)))[-1]\n",
     "    with torch.autocast(device_of(model).type, dtype=torch.bfloat16):\n        return model(torch.tensor(list(ids), dtype=torch.long, device=device_of(model)))[-1].float()\n")],
 "9-bf16-logits-in-reference": [(R, "device=device_of(model)))[-1]\n", "device=device_of(model)))[-1].bfloat16().float()\n")],
 # Phase 2 (2.2): the paged path, killed only because B1 CPU now also runs through a KVPool.
 "10-paged-write-wrong-offset": [(P, "offsets = positions % bs", "offsets = (positions + 1) % bs")],
 "11-paged-gather-in-id-order": [(P, "index = torch.tensor(self.block_ids[", "index = torch.tensor(sorted(self.block_ids)[")],
 "12-paged-reads-unwritten-tail": [(P, "g.shape[3])[:, :n]", "g.shape[3])")],
 # 2.5: the prefix cache, killed by B1 CPU [paged+prefix] or the C contract tests.
 "13-prefix-key-ignores-parent": [(X, "key = (parent, tuple(", "key = (0, tuple(")],
 "14-prefix-refeeds-whole-prompt": [(E, "next_input = request.prompt_ids[len(cache):]", "next_input = request.prompt_ids")],
 "15-prefix-matches-last-token": [(X, "for _, key in self._keys(token_ids[:-1]):", "for _, key in self._keys(token_ids):")],
 # Phase 3 (3.1-3.3): the scheduler, batch engine and packed forward, killed by B1 CPU
 # [batch-staggered]/[batch-all] or the scheduler / batch-engine contract tests.
 "16-batch-resume-feeds-prompt-only": [(S, "            return self.prompt_ids + self.generated\n", "            return list(self.prompt_ids)\n")],
 "17-batch-decode-feeds-first-token": [(S, "        return [self.generated[-1]]", "        return [self.generated[0]]")],
 "18-batch-logits-row-off-by-one": [(Q, "last = torch.tensor([n - 1 for n in", "last = torch.tensor([max(n - 2, 0) for n in")],
 "19-batch-victim-oldest": [(S, "                victim = self.running[-1]\n", "                victim = self.running[1] if len(self.running) > 1 else self.running[-1]\n")],
 "20-batch-head-overtaken": [(S, "                if self.blocks_for(n + 1) > free.num_free:\n                    step.admit_stop = \"blocks\"\n                    break\n",
                              "                if self.blocks_for(n + 1) > free.num_free:\n                    step.admit_stop = \"blocks\"\n                    nxt = [w for w in self.waiting if self.blocks_for(len(w.prompt_ids) + len(w.generated) + 1) <= free.num_free]\n                    if not nxt:\n                        break\n                    self.waiting.remove(nxt[0])\n                    self.waiting.insert(0, nxt[0])\n                    continue\n")],
 "21-batch-no-release-on-finish": [(S, "        if seq.cache is not None:\n            seq.cache.release()\n            seq.cache = None\n        if seq in self.running:", "        if seq in self.running:")],
 "22-batch-positions-from-zero": [(Q, "            starts.append(0 if cache is None else len(cache))", "            starts.append(0)")],
 # Batch-path EOS and length (B1-batch §6: the CPU EOS fallback must cover the batch engine) and
 # the two B5 §2 admission rules, at their decision boundaries.
 "23-batch-eos-not-stopping": [(B, "            if token in self.eos_ids and not s.ignore_eos:", "            if False:")],
 "24-batch-length-before-eos": [(B, "            if token in self.eos_ids and not s.ignore_eos:\n                self._finish(s, \"eos\", None)\n            elif len(s.generated) == s.max_new_tokens:\n                self._finish(s, \"length\", None)",
                                 "            if len(s.generated) == s.max_new_tokens:\n                self._finish(s, \"length\", None)\n            elif token in self.eos_ids and not s.ignore_eos:\n                self._finish(s, \"eos\", None)")],
 "25-batch-eos-ignores-flag": [(B, "            if token in self.eos_ids and not s.ignore_eos:", "            if token in self.eos_ids:")],
 "26-sched-admit-without-next-slot": [(S, "                if self.blocks_for(n + 1) > free.num_free:", "                if self.blocks_for(n) > free.num_free:")],
 "27-sched-budget-charges-decode": [(S, "        budget = self.token_budget\n", "        budget = self.token_budget - len(step.decode)\n")],
 "28-sched-static-admits-mid-flight": [(S, "        elif self.static and busy:", "        elif False and self.static and busy:")],
 "29-metrics-bucket-exclusive": [("src/bellows/metrics.py", "            if value <= bound:", "            if value < bound:")],
 # Phase 5 (bench/prereg/B10.md §8): the Crucible adapter and codec, killed by
 # tests/contract/test_model_crucible.py or tests/b1/test_b1_crucible_cpu.py.
 "30-crucible-gelu-tanh": [(C, "h = F.gelu(F.linear(self.post_attention_layernorm(x), self.up_proj))", "h = F.gelu(F.linear(self.post_attention_layernorm(x), self.up_proj), approximate=\"tanh\")")],
 "31-crucible-kv-heads-halved": [(C, "        num_key_value_heads=heads,", "        num_key_value_heads=heads // 2,")],
 "32-crucible-head-untied": [(C, "        self.lm_head = self.embed_tokens            # tied (Crucible ADR-0006)", "        self.lm_head = torch.nn.Parameter(torch.randn_like(self.embed_tokens), requires_grad=False)")],
 "33-crucible-decode-drops-eos": [(C, "        return self.tokenizer.decode(list(ids))", "        return self.tokenizer.decode([i for i in ids if i != self.eos_id])")],
}
for name, edits in MUTANTS.items():
    for path, a, b in edits:
        p = root / path
        text = p.read_text()
        assert text.count(a) == 1, (name, a)
        p.write_text(text.replace(a, b))
    diff = subprocess.run(["git", "diff", "--", "src"], cwd=root, capture_output=True, text=True, check=True).stdout
    target = out / "survivors" if name in SURVIVORS else out
    target.mkdir(exist_ok=True)
    (target / f"{name}.patch").write_text(diff)
    subprocess.run(["git", "checkout", "-q", "src"], cwd=root, check=True)
    print(name, len(diff.splitlines()))
