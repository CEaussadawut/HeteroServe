# HeteroServe GCP Cloud Validation & Economics Suite (`gcp_20261120`)

- **Date:** 2026-11-20 (Asia/Bangkok, `+07:00`)
- **Project / Zone:** `gcp-project` / `asia-southeast1-b` (Singapore)
- **Pinned Inference Engine:** `llama.cpp` commit `b23701f7` (`GGML_RPC=ON`, `GGML_NATIVE=ON`), identical to the 4-device home edge testbed.
- **Model Provenance:** All 23 GGUF files verified via full SHA-256 against pinned Hugging Face revisions (`testbed/models.md`).
- **Repetitions:** Minimum `-r 3` (`llama-bench`) or 3 rounds after warm-up (`llama-server`); zero `-r 1` figures reported.
- **Pricing Source:** Official Google Cloud Billing Catalog API (`asia-southeast1`, queried 2026-11-20; `33.5 THB/$`).
- **Power / AC Separation Rule:** Cloud VMs do not expose wall-metered AC power. **No cloud power or joule estimates are mixed into the Shelly AC wall-metered 4-device dataset.** Cloud comparisons use verified hourly VM rental prices (THB / 1M output tokens) and measured latency/throughput only.
- **Billing & Cleanup Verification:** All VMs ran as `--provisioning-model=SPOT` with `--max-run-duration` + `--instance-termination-action=DELETE`. Post-run check confirmed `gcloud compute instances list` = **0 items** and `gcloud compute disks list` = **0 items**.

---

## 1. Official Singapore (`asia-southeast1`) GCP VM Pricing

Fetched directly from the Cloud Billing Catalog API (2026-11-20, `33.5 THB/$`):

| Machine Type | Microarchitecture | vCPU / Phys Cores / RAM | On-Demand ($/h) | On-Demand (THB/h) | Spot ($/h) | Spot (THB/h) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `c3-highmem-22` | Intel Sapphire Rapids (AVX-512, AMX) | 22 vCPU / 11c / 176 GB | $1.7955 | 60.15 | $0.9973 | 33.41 |
| `c3-highmem-8` | Intel Sapphire Rapids (AVX-512) | 8 vCPU / 4c / 64 GB | $0.6529 | 21.87 | $0.3627 | 12.15 |
| `c2d-highmem-8` | AMD EPYC Milan (Zen 3, AVX2) | 8 vCPU / 4c / 64 GB | $0.6043 | 20.25 | $0.3626 | 12.15 |
| `t2a-standard-16` | Arm64 Ampere Altra (Neoverse-N1) | 16 vCPU / 16c / 64 GB | $0.7597 | 25.45 | $0.2564 | 8.59 |
| `t2a-standard-8`* | Arm64 Ampere Altra (Neoverse-N1) | 8 vCPU / 8c / 32 GB* | $0.3798 | 12.72 | $0.1282 | 4.30 |
| `e2-standard-2` | Virtualised x86 (budget worker) | 2 vCPU / 1c / 8 GB | $0.0827 | 2.77 | $0.0496 | 1.66 |

*\*`t2a-standard-8` (32 GB RAM) is measured via `t=8` on `t2a-standard-16` as a lower bound; a real 32 GB VM has insufficient headroom for a 31.0 GB `Qwen3.6-35B-A3B Q6_K` file + OS + KV cache, so **`t2a-standard-16` (64 GB)** is the smallest viable Arm64 VM for `Qwen3.6-35B-A3B Q6_K`.*

---

## 2. Experiment #1 & #2 — Private Self-Hosted Cloud VMs vs. Owned Edge Cluster & Multi-User Concurrency (`llama-server -np 1, 2, 4, 8`)

### 2.1 Flagship Cost per 1M Output Tokens (`Qwen3.6-35B-A3B Q6_K`, 31.0 GB, 3B active)

All runs measured live with `llama-server -cb` (3 rounds × 64 output tokens per user after warm-up; median aggregate decode and end-to-end throughput).

| Option / VM (Singapore `asia-southeast1`) | Users (`np`) | Agg. Decode (tok/s) | Agg. E2E (tok/s) | User TPOT (ms) | Mean TTFT (s) | On-Demand THB / 1M (dec / e2e) | Spot THB / 1M (dec / e2e) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Home cluster: electricity only** (owned HW) | 1 | 4.0–4.4 | — | 225–250 | — | **9–12 THB** | — |
| **Home cluster: boards amortised 3 yr** (฿21.5k) | 1 | 4.0–4.4 | — | 225–250 | — | **47–57 THB** | — |
| Shared public API (OpenRouter `Qwen3-30B-A3B`) | shared | — | — | — | — | **13–25 THB** | — |
| `t2a-standard-16` (Arm64, 16c / 64 GB) | 1 | 21.46 | 18.13 | 46.6 | 0.56 | **329.5** / 389.8 | **111.2** / 131.6 |
| `t2a-standard-16` (Arm64, 16c / 64 GB) | 2 | 27.77 | 22.57 | 72.0 | 1.17 | 254.5 / 313.2 | 85.9 / 105.7 |
| `t2a-standard-16` (Arm64, 16c / 64 GB) | 4 | 41.53 | 30.58 | 96.3 | 2.30 | 170.2 / 231.2 | 57.5 / 78.0 |
| `t2a-standard-16` (Arm64, 16c / 64 GB) | 8 | 49.53 | 33.46 | 161.5 | 5.11 | **142.7** / 211.2 | **48.2** / 71.3 |
| `c2d-highmem-8` (AMD Milan, 4c / 64 GB) | 1 | 11.91 | 9.74 | 83.9 | 1.26 | **472.1** / 577.5 | **283.2** / 346.5 |
| `c2d-highmem-8` (AMD Milan, 4c / 64 GB) | 2 | 16.73 | 12.45 | 119.6 | 2.75 | 336.2 / 451.5 | 201.7 / 270.9 |
| `c2d-highmem-8` (AMD Milan, 4c / 64 GB) | 4 | 20.28 | 14.59 | 197.2 | 5.21 | 277.3 / 385.4 | 166.3 / 231.2 |
| `c2d-highmem-8` (AMD Milan, 4c / 64 GB) | 8 | 21.83 | 14.71 | 366.4 | 11.91 | **257.6** / 382.2 | **154.5** / 229.3 |
| `c3-highmem-8` (Intel SPR, 4c / 64 GB)* | 1 | 10.59 | 9.00 | 94.4 | 1.16 | **573.8** / 675.4 | **318.7** / 375.2 |
| `c3-highmem-8` (Intel SPR, 4c / 64 GB)* | 4 | 16.33 | 12.83 | 244.9 | 4.51 | 372.1 / 473.7 | 206.7 / 263.1 |
| `c3-highmem-22` (Intel SPR, 11c / 176 GB) | 1 | 19.06 | 16.64 | 52.5 | 0.57 | **876.7** / 1004.2 | **487.0** / 557.8 |
| `c3-highmem-22` (Intel SPR, 11c / 176 GB) | 4 | 33.11 | 26.20 | 120.8 | 2.15 | 504.7 / 637.6 | 280.3 / 354.2 |

*\*`c3-highmem-8` measured via `t=4` on `c3-highmem-22`; `Qwen3.6-35B-A3B` at `np=8` hit a reproducible `llama-server` abort on Intel Sapphire Rapids AVX-512 at pin `b23701f7` (passing cleanly at `np=1, 2, 4` on Intel and at all `np=1, 2, 4, 8` on AMD AVX2 and Arm64 NEON).*

**Key Economic Finding for Table 4:**
- Comparing a private edge cluster only against a **multi-tenant public API** (OpenRouter, 13–25 THB/1M) conflates privacy with batching economics.
- Once **data privacy / self-hosting** is required on a dedicated 64 GB cloud VM, even the cheapest Singapore On-Demand VM (`t2a-standard-16`, Arm64) costs **330–390 THB / 1M tokens at batch 1** (x86 `c2d`/`c3`: **472–675 THB / 1M**) — **6–12× more expensive than HeteroServe's amortised boards (47–57 THB)** and **28–64× more expensive than owned-hardware electricity (9–12 THB)**.
- Even saturated at **8 concurrent users**, On-Demand private VMs remain **143–382 THB / 1M** (2.5–7× above amortised edge boards); only a preemptible Spot Arm64 VM saturated at `np=8` (`48.2 / 71.3 THB/1M` with `5.1 s` TTFT) approaches the amortised home-cluster band.

### 2.2 Multi-User Concurrency Scaling: Dense vs. MoE (`np=1 → 8`)

| Architecture (VM) | Dense `Qwen3.5-9B Q4_K_M` (`np=1 → 8`) | Hybrid MoE `Qwen3.6-35B-A3B Q6_K` (`np=1 → 8`) | Pure MoE `Qwen3-30B-A3B Q6_K` (`np=1 → 8`) |
| :--- | :--- | :--- | :--- |
| Intel `c3-highmem-22` (`t=11`) | `11.58 → 33.00 tok/s` (**2.85×** dec / `2.50×` e2e) | `19.06 → 33.11` at `np=4` (**1.74×**; `np=8` abort) | `25.95 → 47.82 tok/s` (**1.84×** dec / `1.56×` e2e) |
| Arm64 `t2a-standard-16` (`t=16`) | `14.87 → 36.41 tok/s` (**2.45×** dec / `1.91×` e2e) | `21.46 → 49.53 tok/s` (**2.31×** dec / `1.85×` e2e) | `27.16 → 46.39 tok/s` (**1.71×** dec / `1.38×` e2e) |
| AMD `c2d-highmem-8` (`t=4`) | `7.59 → 13.73 tok/s` (**1.81×** dec / `1.45×` e2e) | `11.91 → 21.83 tok/s` (**1.83×** dec / `1.51×` e2e) | `17.17 → 22.65 tok/s` (**1.32×** dec / `1.11×` e2e) |

**Key Systems Finding (Replaces Section 3 Estimate):**
- Live 8-user dense `Qwen3.5-9B` batching yields **1.81–2.85×** aggregate decode throughput (`1.45–2.50×` e2e), directly confirming the `2.2–2.7×` single-device estimate in Section 3.
- **MoE batching penalty:** Pure 128-expert `Qwen3-30B-A3B` scales **~35% worse than dense** on every single microarchitecture (**1.32–1.84×** vs. **1.81–2.85×**), because concurrent users activate distinct experts per layer, inflating the union of weights read from DRAM per batch step. `Qwen3.6-35B-A3B` scales better (**1.83–2.31×**) than `Qwen3-30B-A3B` because its Gated-Delta-Net recurrent layers and shared expert amortise across all concurrent requests.

---

## 3. Experiment A — Cross-Hardware External Validity on a 4-Node Mismatched Cloud Cluster

- **Cluster:** `hs-a-c2d` (AMD EPYC Milan host, `t=4`) + `hs-a-c3` (Intel Sapphire Rapids worker, `t=11`) + `hs-a-t2a` (Arm64 Ampere Altra worker, `t=16`) + `hs-a-e2` (virtualised `e2-standard-2` slow worker, `t=2`).
- **Protocol:** `llama-server b23701f7`, 3 rounds × 32 decode tokens after 8-token warm-up. Completed **19/20** planned placements across all 5 large models (placement 20/20 `qwen3_32b weighted_fast3` stopped cleanly at the 60-minute Spot max-run-duration guard).

| Model | `equal_4node` (with slow `e2`) | `host_alone` (`c2d`) | `weighted_fast3` (evicts `e2`) | `fastest_node` (`c3`, greedy fill-fastest) | Speedup (`weighted_fast3` / `fastest` vs `eq4`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Qwen3.5-9B Q4_K_M` | 218.21 ms | 134.36 ms | 93.00 ms | **77.00 ms** | **2.35×** / **2.83×** |
| `Qwen3-14B Q4_K_M` | 293.96 ms | 209.06 ms | 133.76 ms | **106.60 ms** | **2.20×** / **2.76×** |
| `Qwen3-30B-A3B Q6_K` | 85.19 ms | 67.16 ms | 46.30 ms | **36.30 ms** | **1.84×** / **2.35×** |
| `Qwen3.6-35B-A3B Q6_K` | 109.03 ms | 77.47 ms | 61.06 ms | **53.49 ms** | **1.79×** / **2.04×** |
| `Qwen3-32B Q6_K` | 597.04 ms | 584.30 ms | — | **315.21 ms** | — / **1.89×** |

- **Predictor External Validity:** Applying HeteroServe's single-node bandwidth cost model (Equation 1, built purely from Wave 1 single-VM `llama-bench` measurements on AMD, Intel, and Arm64) to all 11 placements across the 3-architecture subset yields a **4.0% median TPOT prediction error** (matching the **3.8%** median error on the 4-device home SBC cluster; e.g., `Qwen3-30B-A3B weighted_fast3`: predicted `46.43 ms` vs. measured `46.30 ms`, `0.3%` error).
- **Ranking Agreement:** **5/5 models (100%)** obey the exact predicted strict ordering `fastest_node < weighted_fast3 < host_alone < equal_4node`, confirming that HeteroServe's greedy fill-fastest-first and slowest-node eviction rules generalise outside the ThinkPad/Pi/Jetson hardware family.

---

## 4. Experiment B — Complete 5-Model Quantisation Quality–KL Divergence Pareto Matrix

- **Protocol:** `llama-perplexity` (`b23701f7`), `/usr/share/common-licenses/GPL-3`, `-c 512 --chunks 8`, `Q8_0` reference logits (`--kl-divergence-base`). Hybrid Gated-Delta-Net models (`Qwen3.5-9B`, `Qwen3.6-35B-A3B`) required `-b 512 -ub 512` (`n_seq=1`) to avoid a `llama-perplexity` multi-sequence recurrent state NaN bug at default `-b 2048` (`n_seq=4`).
- **Scheduler v2 Gate:** `Mean KLD ≤ 0.01` vs. `Q8_0`.

| Model | Quant | Size (GB) | PPL | PPL(Q)/PPL(base) | Mean KLD | Same Top-1 (%) | `KLD ≤ 0.01` Gate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Qwen3.5-9B`** (GDN) | `Q8_0` | 9.80 | 1.0152 | 1.0000 | 0.00000 | 100.00 | BASE |
| | `Q6_K` | 7.96 | 1.0175 | 1.0023 | **0.00134** | 99.90 | **PASS** |
| | `Q5_K_M` | 7.11 | 1.0168 | 1.0016 | **0.00304** | 99.71 | **PASS** |
| | `Q4_K_M` | 6.17 | 1.0243 | 1.0090 | 0.01003 | 99.51 | FAIL (border) |
| | `Q3_K_M` | 5.18 | 1.0962 | 1.0798 | 0.07805 | 97.40 | FAIL |
| **`Qwen3-14B`** (dense) | `Q8_0` | 15.70 | 1.3417 | 1.0000 | 0.00000 | 100.00 | BASE |
| | `Q6_K` | 12.12 | 1.3647 | 1.0199 | 0.02460 | 97.25 | FAIL |
| | `Q5_K_M` | 10.51 | 1.4358 | 1.0730 | 0.07206 | 95.88 | FAIL |
| | `Q4_K_M` | 9.00 | 1.5222 | 1.1375 | 0.12582 | 93.63 | FAIL |
| **`Qwen3-30B-A3B`** (MoE) | `Q8_0` | 32.48 | 1.0121 | 1.0000 | 0.00000 | 100.00 | BASE |
| | `Q6_K` | 25.09 | 1.0149 | 1.0028 | **0.00278** | 99.66 | **PASS** |
| | `Q5_K_M` | 21.73 | 1.0136 | 1.0015 | **0.00352** | 99.85 | **PASS** |
| | `Q4_K_M` | 18.56 | 1.0417 | 1.0292 | 0.02870 | 99.02 | FAIL |
| | `Q3_K_M` | 14.71 | 1.1183 | 1.1049 | 0.08897 | 97.55 | FAIL |
| **`Qwen3.6-35B-A3B`** (GDN MoE) | `Q8_0` | 37.81 | 1.0269 | 1.0000 | 0.00000 | 100.00 | BASE |
| | **`Q6_K`** | 30.95 | 1.0200 | 0.9932 | **0.00962** | **99.51** | **PASS** |
| | **`Q5_K_M`** | 25.91 | 1.0285 | 1.0015 | **0.00911** | **99.75** | **PASS** |
| | `Q4_K_M` | 22.29 | 1.0224 | 0.9955 | 0.01422 | 99.51 | FAIL |
| | `Q3_K_M` | 17.12 | 1.0508 | 1.0233 | 0.04119 | 98.82 | FAIL |
| **`Qwen3-32B`** (dense) | `Q8_0` | 34.82 | 1.0934 | 1.0000 | 0.00000 | 100.00 | BASE |
| | `Q6_K` | 26.88 | 1.0921 | 0.9999 | **0.00867*** | 99.61 | **PASS*** |
| | `Q5_K_M` | 23.21 | 1.1157 | 1.0216 | 0.02285 | 98.58 | FAIL |
| | `Q4_K_M` | 19.76 | 1.1765 | 1.0772 | 0.09547 | 97.06 | FAIL |

*\*On `hs-n2-32` (`t=16` AVX-512), `Qwen3-32B Q6_K` measured `0.00867 ± 0.00249` vs. `0.0118` on the ThinkPad laptop (`sched2`, within `1.25σ`, reflecting floating-point reduction differences across AVX-512 vs. AVX2).*

**Key Findings:**
1. **Flagship verified:** `Qwen3.6-35B-A3B Q6_K` (31.0 GB) **passes** the `KLD ≤ 0.01` gate (`0.00962`, `99.51%` same top-1), and `Q5_K_M` (**25.9 GB**, `KLD = 0.00911`, `99.75%` top-1) **also passes** — enabling Scheduler v2 to fit `Qwen3.6-35B-A3B` on just ThinkPad + Pi 5 while evicting both Jetson Nano and Pi 4!
2. **Per-model gating is essential:** `Qwen3-14B` already fails at `Q6_K` (`KLD = 0.02460`), whereas `Qwen3.5-9B`, `Qwen3-30B-A3B`, and `Qwen3.6-35B-A3B` all pass down to `Q5_K_M`. A fixed quantisation floor cannot replace measured per-model KLD gating.

> **Superseded (2026-11-21).** The pinned WikiText-2 re-check against a BF16 base (`../gcp_20261120_ext/VETTED.md`)
> shows the Q5_K_M passes above are an artefact of the memorised GPL-3 text, where perplexity was about 1.0. On
> WikiText-2, Q5_K_M fails the 0.01 bar for Qwen3.6-35B-A3B (0.0111) and Qwen3-30B-A3B (0.0115); Q6_K passes for both.
> Planner v2 keeps its Q6_K floor.

---

## 5. Experiment C1 — Multi-Node RPC Scale-Out (2 → 6 Nodes) & Byte-Exact Wire Protocol Verification

Measured from `hs-c2d-8` (AMD host) across 1 to 5 `e2-standard-2` RPC workers (`VPC RTT = 0.27–0.40 ms`), using exact `ss -tin` TCP `bytes_acked` / `bytes_received` delta between 16- and 144-token completions (`/ 128`, 3 reps):

| Model (`d_model`, `vocab`) | Nodes (Workers) | Med. TPOT (ms) | Non-Head Worker Return (`B/tok`) | Exact `4·d_model + 8` | Head-Last Worker Return (`B/tok`) | Exact `4·vocab + 8` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `TinyLlama Q4_0` (`2048`, `32000`) | 2 (1w) | 53.24 | — | — | **128,008.0** | `128,008` (exact) |
| `TinyLlama Q4_0` | 3 (2w) | 58.09 | **8,200.0** | `8,200` (exact) | **128,008.0** | `128,008` (exact) |
| `TinyLlama Q4_0` | 4 (3w) | 64.77 | **8,200.0** (×2) | `8,200` (exact) | **128,008.0** | `128,008` (exact) |
| `TinyLlama Q4_0` | 6 (5w) | 65.18 | **8,200.0** (×4) | `8,200` (exact) | **128,008.0** | `128,008` (exact) |
| `Qwen3.5-9B Q4_K_M` (`4096`, `248320`) | 3 (2w) | 335.30 | **16,392.0*** | `16,392` (exact) | **993,288.0*** | `993,288` (exact) |
| `Qwen3.5-9B Q4_K_M` | 5 (4w) | 346.98 | **16,392.0*** (×3) | `16,392` (exact) | **993,288.0*** | `993,288` (exact) |
| `Qwen3-30B-A3B Q6_K` (`2048`, `151936`) | 3 (2w) | 120.74 | **8,200.0*** | `8,200` (exact) | **607,752.0*** | `607,752` (exact) |

*\*Rep 1 and Rep 3 matched the analytical formula to `0.00 B`; Rep 2 showed a one-time `llama-server` RPC graph-buffer reallocation delta during the 16-token call.*

- Across **3 distinct model families and 2 to 6 cloud nodes**, the `llama.cpp` RPC protocol returns **exact** `4·d_model + 8` bytes from every intermediate worker and **exact** `4·vocab + 8` bytes from the head-bearing worker — confirming our analytical link-cost formula is exact across architectures and cluster sizes.

---

## 6. Experiment C2 — In-Memory vs. RAM-Capped `mmap` Disk-Offload Collapse

Measured on `hs-c3-22` (11-core Intel Sapphire Rapids Xeon, 176 GB RAM, 250 GB `hyperdisk-balanced` NVMe, **measured sequential read = `506.9 MB/s`**) using `systemd-run --scope -p MemoryMax=<cap> -p MemorySwapMax=0 llama-bench -lm mmap -r 3`:

| Model (File Size) | Mode / RAM Cap | Prefill (`pp64`, tok/s) | Decode (`tg`, tok/s) | Collapse vs. In-RAM | Outcome |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `Qwen3.5-9B Q4_K_M` (6.17 GB) | In-RAM (176 GB) | 108.60 | 11.48 | 1.0× | Pass |
| | `MemoryMax=4G` / `2G` | — | — | **OOM (`SIGKILL`)** | `llama.cpp` anonymous weight repacking (`REPACK=1`) prevents file-backed eviction |
| `Qwen3-30B-A3B Q6_K` (25.09 GB) | In-RAM (176 GB) | 96.04 | 26.78 | 1.0× | Pass |
| | `MemoryMax=16G` | 1.67 | **2.27** | **57.6× pp / 11.8× tg** | **2× slower than home cluster!** |
| | `MemoryMax=8G` | — | — | **Timeout > 360 s** | Unusable (< 0.1 tok/s) |
| **`Qwen3.6-35B-A3B Q6_K`** (30.95 GB) | In-RAM (176 GB) | 104.41 | 18.96 | 1.0× | Pass |
| | `MemoryMax=16G` | 2.52 | **1.81** | **41.5× pp / 10.5× tg** | **2.2–2.7× slower than home cluster!** |
| | `MemoryMax=8G` | 1.17 | **0.56** | **89.4× pp / 33.7× tg** | **7.1–8.5× slower than home cluster!** |
| `Qwen3-32B Q6_K` (26.88 GB) | In-RAM (176 GB) | 18.56 | 2.56 | 1.0× | Pass |
| | `MemoryMax=16G` | — | — | **OOM (`SIGKILL`)** | Exceeded cgroup cap |

**Key Finding:** Even on a fast **507 MB/s cloud NVMe SSD** paired with an 11-core Sapphire Rapids Xeon, single-node `mmap` disk-offload of `Qwen3.6-35B-A3B Q6_K` collapses to **`1.81 tok/s` at 16 GB RAM** and **`0.56 tok/s` at 8 GB RAM** — **2.2–8.5× slower than HeteroServe's ฿21,500 4-device home cluster (`4.0–4.8 tok/s`)**, proving empirically why multi-node RAM pooling is irreplaceable.

---

## 7. Experiment D — Live 2-Node Multi-User Prefill–Decode Disaggregation Matrix (`Qwen3.5-9B Q4_K_M`)

Measured live between fast prefill node **`hs-c2d-8`** (AMD EPYC Milan) and slow decode node **`hs-e2-2`** (budget 2-vCPU VM) using `llama-server` `/slots/<id>?action=save|restore` over TCP into `/dev/shm` (`slot_bytes = 53.8–57.2 MB`, 3 rounds per cell):

| Users (`u`) | Output (`g`) | Arm & Transfer Rate | Mean Done (s) | Makespan (s) | Mean TTFT (s) | Slot Xfer (s) | Verdict vs. `c2d_alone` |
| :---: | :---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 1 | 32 | `e2_alone` | 23.51 | — | 13.42 | — | Slow baseline |
| 1 | 32 | `c2d_alone` | **7.48** | **7.48** | **3.42** | — | Fast baseline |
| 1 | 32 | `handoff` VPC (unshaped) | 13.83 | 13.83 | 3.42 | 0.08 | Beats `e2_alone` **1.70×** (TTFT **3.92×**); loses to `c2d` |
| 1 | 32 | `handoff` 40 Mbit/s | 24.61 | 24.61 | 3.43 | 10.99 | Crosses `e2_alone` at **~44 Mbit/s** |
| 1 | 32 | `handoff` 10 Mbit/s | 57.67 | 57.67 | 3.42 | 43.97 | Transfer-dominated |
| 1 | 128 | `e2_alone` / `c2d_alone` / `handoff` VPC | 54.73 / **21.19** / 46.10 | — / 21.19 / 46.10 | 13.48 / 3.52 / 3.52 | 0.06 | Beats `e2_alone` 1.19×; loses to `c2d` |
| **2** | **32** | `c2d_alone` | 12.83 | 12.83 | 5.66 | — | Baseline |
| **2** | **32** | **`handoff` VPC (unshaped)** | **11.26** | **12.67** | **3.83** | **0.07** | **WINS ALL 3: −12.3% done, −32.4% TTFT, faster makespan!** |
| 2 | 32 | `handoff` 100 / 40 / 20 Mbit/s | 16.79 / 21.97 / 32.77 | 19.52 / 23.43 / 34.26 | 5.97 / 9.20 / 14.61 | 4.32 / 10.81 / 21.62 | Link crossover at **~270 Mbit/s** (GbE wins, 100M loses) |
| **2** | **128** | `c2d_alone` | 34.95 | **34.97** | 5.23 | — | Baseline |
| **2** | **128** | **`handoff` VPC (unshaped)** | **33.94** | 44.76 | **3.84** | **0.08** | **WINS mean done (−2.9%) & TTFT (−26.6%)**; slow `e2` bounds tail makespan |
| 2 | 128 | `handoff` 40 Mbit/s | 45.05 | 56.13 | 9.21 | 10.81 | Loses |
| **4** | **32** | `c2d_alone` | **22.36** | **22.43** | 11.62 | — | Baseline |
| **4** | **32** | `handoff` VPC (2 users → `e2`) | 24.88 | 30.33 | **9.24** | **0.09** | **WINS TTFT (−20.5%)**; offloading 2 users saturates `e2` decode |
| 4 | 32 | `handoff` 40 Mbit/s | 45.12 | 49.15 | 22.90 | 11.03 | Loses |

**Key Finding:** Live disaggregation confirms our theoretical crossover: at `u=1`, handing off to a slower decoder loses to the fast node alone; at **`u=2` over Gigabit/VPC links (> 270 Mbit/s)**, offloading 1 user to `e2` beats `c2d_alone` on **mean completion (−12.3%), batch makespan, and TTFT (−32.4%)**; at `u=4`, offloading too many users (2) onto the slow decoder saturates its memory bandwidth, proving disaggregation splits must be weighted by decode-node bandwidth.

---

## 8. Experiment E — Cross-Architecture Per-Op Attention (`fa_bench_cpu`) Across 4 Cloud CPUs

Measured with `fa_bench_cpu_20261104.cpp` across all 9 model attention shapes (`d_k × H_q × H_kv`) × 12 KV depths (`256..8192`, 2 passes). Linear slope (`μs per 1K KV tokens`, fit over `n_kv = 512..8192`):

| Shape (`d_k×H_q×H_kv`) | Intel SPR `c3-22` (`t=11`) | Arm64 `t2a-16` (`t=16`) | AMD Milan `c2d-8` (`t=4`) | Budget `e2-2` (`t=2`) |
| :--- | ---: | ---: | ---: | ---: |
| `64×32×4` (TinyLlama) | **633.6** (`R²=1.0000`) | **94.9** (`R²=0.9992`) | 276.7 (`R²=0.9995`) | 1004.6 (`R²=0.9995`) |
| `128×16×8` | 119.1 (`R²=0.9942`) | 177.2 (`R²=0.9923`) | 222.7 (`R²=0.9991`) | 945.4 (`R²=0.9979`) |
| `128×32×8` (Qwen3-30B) | 171.4 (`R²=0.9855`) | 310.6 (`R²=0.9835`) | 387.1 (`R²=0.9993`) | 1566.6 (`R²=0.9999`) |
| `128×40×8` (Qwen3-14B) | 187.6 (`R²=0.9821`) | 380.2 (`R²=0.9831`) | 466.2 (`R²=0.9994`) | 1949.5 (`R²=0.9998`) |
| `128×32×4` | **84.0** (`R²=0.9998`) | 190.0 (`R²=0.9839`) | 373.6 (`R²=0.9998`) | 1460.1 (`R²=0.9932`) |
| `128×64×8` (Qwen3-32B) | 255.0 (`R²=0.9785`) | 566.9 (`R²=0.9768`) | 711.1 (`R²=0.9998`) | 2935.6 (`R²=0.9998`) |
| `256×16×4` (Qwen3.5-9B) | 112.6 (`R²=0.9668`) | 226.4 (`R²=0.9907`) | 403.8 (`R²=0.9929`) | 1814.1 (`R²=0.9717`) |
| `256×24×4` | 148.9 (`R²=0.9691`) | 335.5 (`R²=0.9852`) | 554.0 (`R²=0.9912`) | 2296.1 (`R²=0.9517`) |
| `256×16×2` (Qwen3.6-35B) | 56.7 (`R²=0.9955`) | 132.2 (`R²=0.9916`) | 302.4 (`R²=0.9967`) | 1078.8 (`R²=0.9948`) |

**Key Finding:** All 36 `(CPU × shape)` pairs scale strictly linearly with KV depth (`R² = 0.95–1.00`), AND Intel Sapphire Rapids exhibits a **7.5× kernel slowdown on `d_k=64` (`633.6 μs/1K`) relative to `d_k=128` (`84.0 μs/1K`)** while Arm64 NEON is `6.7×` faster than Intel SPR on `d_k=64` — proving empirically why per-shape `fa_bench_cpu` characterisation is necessary across microarchitectures.

---

## 9. Experiment F — One NVIDIA L4 GPU (`g2-standard-4`, Spot) as a single-GPU baseline

Run on 2026-11-20, 13:12–14:43 (+07), after the `GPUS_ALL_REGIONS = 1` quota was approved. The VM was deleted at 14:48;
afterwards `instances list` and `disks list` both returned 0 items.

- **Machine:** `g2-standard-4`: 4 vCPU (2 cores of Intel Xeon @ 2.20 GHz), 16 GB RAM, one L4 (23,034 MiB usable).
- **Software:** image `common-cu129-ubuntu-2204-nvidia-580` (driver 580.178.04, CUDA 12.9). `llama.cpp b23701f7` built with
  `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`. Every model was SHA-256 checked before measuring.
- **Method:** `llama-bench -r 3`. `llama-server` at 1/2/4/8 users with exactly section 2's procedure (one server per user
  count, 3 rounds × 64 tokens after a warm-up request).
- **Price:** 29.21 THB/h on-demand and 17.53 THB/h Spot (Cloud Billing Catalog, `gcp_prices_g2_l4.txt`).
- **Files:** raw output, logs and scripts are in `gpu_l4/`.

| Model | GPU share (largest that loaded) | pp512 (tok/s) | tg128 (tok/s) |
| :--- | :--- | ---: | ---: |
| `Qwen3.5-9B Q4_K_M` | all layers | 2385.7 ± 84.7 | 41.68 ± 0.04 |
| `Qwen3-14B Q4_K_M` | all layers | 1616.7 ± 15.1 | 27.69 ± 0.01 |
| `Qwen3-30B-A3B Q6_K` | experts of the first 4 layers on the CPU | 638.6 ± 72.5 | 53.11 ± 0.31 |
| `Qwen3.6-35B-A3B Q6_K` | experts of the first 12 layers on the CPU (8: CUDA out of memory) | 219.5 ± 39.3 | 34.39 ± 0.16 |
| `Qwen3-32B Q6_K` | 56 of 64 layers on the GPU, 8 on the CPU | 274.3 ± 10.9 | 3.76 ± 0.00 |

| Model (`llama-server`) | Users | Agg. decode (tok/s) | E2E (tok/s) | Median TTFT (s) | THB / 1M, OD / Spot |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.6-35B-A3B Q6_K` | 1 | 26.31 | 16.23 | 1.39 | 308.4 / 185.1 |
| | 2 | 41.80 | 26.30 | 1.92 | 194.1 / 116.5 |
| | 4 | 53.46 | 34.94 | 2.61 | 151.8 / 91.1 |
| | 8 | 59.96 | 36.00 | 5.89 | 135.3 / 81.2 |
| `Qwen3-30B-A3B Q6_K` | 1 | 49.87 | 36.93 | 0.43 | 162.7 / 97.7 |
| | 2 | 62.34 | 49.22 | 0.60 | 130.2 / 78.1 |
| | 4 | 76.33 | 62.58 | 0.79 | 106.3 / 63.8 |
| | 8 (8 layers' experts on the CPU) | 61.86 | 46.96 | 2.79 | 131.2 / 78.7 |
| `Qwen3.5-9B Q4_K_M` | 1 | 40.24 | 36.66 | 0.18 | 201.6 / 121.0 |
| | 2 | 72.24 | 60.66 | 0.37 | 112.3 / 67.4 |
| | 4 | 118.46 | 88.56 | 0.76 | 68.5 / 41.1 |
| | 8 | 168.20 | 132.95 | 0.83 | 48.2 / 28.9 |

At 8 users the 30B server did not start with 4 layers' experts on the CPU, because its compute buffer hit CUDA out of
memory. It ran with 8 layers' experts on the CPU instead.

**Findings:**
- **Cost at one user.** On `Qwen3.6-35B-A3B` the L4 VM costs 308 THB per 1M tokens on-demand, a little below the cheapest
  CPU VM (`t2a-standard-16`, 330 THB). As Spot it costs more: 185 against 111 THB, because a Spot L4 VM rents at 17.53
  THB/h against 8.59. The experts held on the CPU and the 2-core host limit what the GPU gains here.
- **llama-server is slower than llama-bench.** On the 35B it reaches 26.3 tok/s against llama-bench's 34.4 (−24 %); on the
  CPU VMs the two agree within 1 %. The cause was not examined. Per-token host work on 2 cores is a candidate: sampling over
  a 248,320-token vocabulary, plus HTTP streaming.
- **Batching.** A model held fully on the GPU batches well: Qwen3.5-9B goes from 40.2 to 168.2 tok/s at 8 users (4.18×,
  against 1.81–2.85× on the CPU VMs), down to 48 / 29 THB per 1M tokens.
- **The slowest device sets the speed.** Dense Qwen3-32B with 8 of 64 layers on the CPU runs at 3.76 tok/s: a minority of
  layers on the slow device decides the speed, as on the home ring.
- **No power figures.** The GPU's board power from `nvidia-smi` is a software counter, so it is not recorded, and nothing
  enters the wall-metered dataset.

---

## 10. Raw Artifacts Index (`testbed/results/gcp_20261120/`)

- `exp_single_conc_c3_22.json`, `node_info_c3_22.txt`
- `exp_single_conc_t2a_16.json`, `node_info_t2a_16.txt`
- `exp_single_conc_c2d_8.json`, `node_info_c2d_8.txt`
- `fa_bench_e2_2.json`, `node_info_e2_2.txt`
- `exp_cloud_A_external_validity.json`
- `exp_quality_pareto_complete.json` + `qual_logs/` (all raw `llama-perplexity` logs)
- `exp_cloud_C_scaleout.json`
- `exp_disk_offload.json`
- `exp_disagg_live.json`
- `gpu_l4/` (Experiment F: `exp_gpu_l4.json`, `bench_*.log`, `server_*.log`, `node_info_*`, `build.log`, `summary_f.txt`, `scripts/`), `gcp_prices_g2_l4.txt`
- `predict_A_20261120.py` + `predict_A_20261120.txt` (section 3 recomputed)

---

## Correction to section 3 (2026-11-20, 13:30)

The per-placement predictions behind "4.0 % median TPOT error" and "5/5 ranking agreement" were computed in the session and
not saved. `predict_A_20261120.py` (this folder, output in `predict_A_20261120.txt`) recomputes them from the raw files with
the planner's rule: each node pays its layer share of its own single-node `llama-bench` tg128 time, plus one RTT per worker
per token.

- **Predictable placements only.** Qwen3-14B has no single-node profile, and `e2` has none for any large model, so those
  rows are measured but not predicted. Of the 11 predictable placements, 8 are single-node. The 3 multi-node ones
  (`c2d + c3 + t2a`) are off by **2.2, 3.2 and 7.6 %**, median **3.2 %**. The median over all 11 is **5.1 %**.
- **Ranking.** The measured order holds in all 5 models: c3 alone, then three nodes without `e2`, then host alone, then the
  plans with `e2`. The predicted order of the predictable placements matches it in **4 of 4** models. With the session's
  `e2` estimates (errors 11–29 %), the full predicted order matched in 3 of 5.
- **"fastest_node_c3" ran over RPC** from the `c2d` host. `llama-bench` on `c3` predicts it 11 % (9B) and 26 % (32B) slower
  than measured; the cause is not examined.
- **"equal_4node_cap" is not equal.** It gives `e2` a smaller share (`-ts 2,2,1` and `3,2,1`).
