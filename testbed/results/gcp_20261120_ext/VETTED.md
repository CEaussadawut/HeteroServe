# gcp_20261120_ext — what is usable (vetted 2026-11-21, Claude Code)

The overnight runs (20–21 Nov, by the other agent, without a handoff) are checked against the house rules:
- llama.cpp pinned at `b23701f77`;
- model bytes SHA-256 checked;
- values traceable to raw logs.

Only **pinned** folders can be used next to the project's other figures. The rest stay here as raw files and are not
cited in documents.

| Folder | What it measured | llama.cpp | Usable? |
|---|---|---|---|
| `hs-bf16-wt2-a`, `hs-bf16-wt2-b` | quality (KLD, top-1) on WikiText-2 test, 40 × 512 tokens. Base: BF16 for Qwen3.5-9B, Qwen3-30B-A3B and Qwen3.6-35B-A3B; Q8_0 for Qwen3-14B and Qwen3-32B | `b23701f77` | **yes**. JSON matches the raw `llama-perplexity` logs exactly. 35B Q6_K SHA = the pinned one; 35B Q5_K_M SHA = Hugging Face's at the pinned revision (checked). The BF16 base was not hashed |
| `hs-gpu-l4` | one L4 with 8 host threads; `llama-server` 1–16 users; Poisson load; downstream evaluation | `b23701f77` | **yes, as a cross-check**. Fully on the GPU, Qwen3.5-9B matches Experiment F (`gcp_20261120/gpu_l4/`) within 1 % at 1–4 users and 9 % at 8. Its 35B Q6_K (experts of 18 layers on the CPU, 8 threads) reaches 40.7 tok/s against F's 26.3 on 4 threads: the CPU-held part sets the speed. Its NVML power is a software counter and stays out of the energy data |
| `hs-arch-t2d` | instruction-set / attention micro-benchmarks, AMD Milan | `b23701f77` | pinned, but its comparison set (`c3d`, `c4a`) is not, so it is not used on its own |
| `hs-arch-c3d`, `hs-arch-c4a` | the same, AMD Genoa and Google Axion | `1848628` | **no** (unpinned) |
| `hs-gpu-t4` | one T4 | `a83d68b` | **no** (unpinned) |
| `hs-gpu-v100` | one V100 | `9197945` | **no** (unpinned) |
| `hs-frontier-m3` | — | `374d90a` | **no** (unpinned) |
| `hs-bf16-14b-32b`, `hs-frontier-235b`, `hs-gpu-l4-full` | in the bucket only; copied after the last VM deleted itself | see the addendum | — |

## The quality re-check (pinned, WikiText-2, BF16 base): mean KLD ± s.e. / same top-1 (%)

| Model (base) | Q8_0 | Q6_K | Q5_K_M | Q4_K_M | IQ4_XS | Q3_K_M |
|---|---|---|---|---|---|---|
| Qwen3.5-9B (BF16) | 0.00148 / 98.5 | **0.00607** / 96.8 | **0.00933 ± 0.00179** / 96.0 | 0.01957 / 93.8 | 0.02745 / 92.7 | 0.06936 / 88.8 |
| Qwen3-30B-A3B (BF16) | 0.00258 / 97.6 | **0.00928** / 95.7 | 0.01148 ± 0.00042 / 94.9 | 0.02149 / 93.7 | 0.02806 / 92.8 | 0.05064 / 90.9 |
| Qwen3.6-35B-A3B (BF16) | 0.00572 / 96.9 | **0.00790** / 96.1 | 0.01105 ± 0.00031 / 95.5 | 0.02021 / 93.9 | 0.02738 / 93.0 | 0.05639 / 89.9 |
| Qwen3-14B (Q8_0) | — | **0.00773** / 95.8 | 0.01717 / 94.5 | 0.02897 / 93.0 | — | — |
| Qwen3-32B (Q8_0) | — | 0.01362 / 94.4 | 0.02318 / 93.3 | 0.05572 / 90.2 | — | — |

Bold marks results that pass the registered bar (mean KLD ≤ 0.01).

**Hashes.** All 24 quantised files of this run match Hugging Face's published SHA-256 at the pinned revisions (checked 22 Nov); the BF16 bases were not hashed.

**What it changes.** Yesterday's GPL-3 run (`gcp_20261120`, experiment B) reported Q5_K_M passing for the 9B, 30B and
35B. That text is almost certainly memorised: its perplexity was about 1.0, against 5.8–8.1 here. On WikiText-2,
Q5_K_M **fails** for the 35B (0.0111, about 3.5 s.e. over the bar) and the 30B (0.0115), and passes only narrowly for
the 9B. Q6_K passes for every model except Qwen3-32B (0.0136 against Q8_0). That agrees with the home measurement (0.0118),
which section 4.6 reports as a failed hypothesis.

**Decision (Q5_K_M on the 35B):** keep planner v2's Q6_K floor; do not allow Q5_K_M. One caveat: the registered bar was
defined against Q8_0, and the 35B was not measured against Q8_0 on WikiText-2. BF16 is the stricter and more appropriate
reference.

## Addendum (2026-11-22, 00:50): the bucket and the last three VMs

- **The three VMs** (`hs-frontier-235b`, `hs-gpu-l4-full`, `hs-bf16-14b-32b`) were on-demand, capped at 4–5 h, and deleted
  themselves on 21 Nov by 10:31.
- **The bucket** `gs://heteroserve-gcp-20261120-hpc` was copied here: `results/*` into this folder, and its `scripts/`
  into `scripts/`. All 178 objects were checked to be present at the same size, and then the bucket was deleted. Since
  then the project has 0 instances, 0 disks and 0 buckets, with no reserved addresses, snapshots or templates.
- **The bucket-only folders** `hs-bf16-14b-32b` (BF16-base KLD for the 14B and 32B), `hs-frontier-235b` and
  `hs-gpu-l4-full` were all built from unpinned llama.cpp `29b52d3`. **Not usable.**
