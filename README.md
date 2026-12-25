# HeteroServe

**Where should the prefill, decode and layers of a large language model run across a cluster of cheap, mismatched
devices, so that latency, throughput and energy per token come out right together?** HeteroServe answers by measurement.
This repository holds its code and measurements. It is a senior project in Computer Engineering at King Mongkut's
Institute of Technology Ladkrabang (KMITL), project CE69-43.

The cluster is a ThinkPad T580 laptop, a Raspberry Pi 5 (8 GB), a Raspberry Pi 4 (8 GB) and a Jetson Nano (4 GB). They
are pooled with llama.cpp's RPC backend at one pinned revision (`b23701f7`). Energy is measured at the wall on all four
outlets, at 5 Hz, by a metering power strip.

This release is from 26 December 2026 (tag `v2026.12.26`) and holds the studies measured in full through 24 December 2026.
The project continues until April 2027.

## How a study works

Each study is registered before it runs. A read-only prediction file, pinned by SHA-256, says what the planner expects and
what counts as holding. The run follows under `systemd-run`, with its raw output kept. A score then marks each test HOLDS
or FAILS. Failed predictions stay in the record (`testbed/benchmarks.md`) as found.

## Some results

Each result below is a study in `testbed/benchmarks.md`. Its registration is in `testbed/dataset/` and its raw data in
`testbed/results/`.

- **The four-node evaluation (20–21 Oct):** on 10 model configurations from 1.1B to 30B parameters, the planner's placement
  was 1.70–2.40× faster than llama.cpp's default split, with 34–49 % less energy per token. Over all 48 placements served,
  its predicted time per token was off by a median of 3.8 % (at most 16.9 %).
- **Speculative decoding without a draft model (sp12, 5 Nov).** Qwen3.6-35B-A3B Q6_K is 31 GB, more than any one of the
  devices has free. It ran pooled across all four, with its own multi-token-prediction head drafting one token per check.
  That was faster on all 12 test prompts, by 1.01–1.19× (geometric mean 1.149). The cost model was within 3.4 % on
  every prompt. On another pooled 35B plan (sp10c, 3 Nov), the best drafting setting gained 1.21× on free text and 1.43× on
  copying.
- **The same on Qwen3.5-9B (sp11, 4 Nov):** 1.07–1.23× and 1.17–1.34× faster on its two pooled plans (geometric means
  1.155 and 1.274).
- **Switching idle boards off (so4, 24 Oct):** cutting the idle Pi 4's outlet saved 3.41 J per token (5.7 %), with speed
  unchanged.
- **Against prima.cpp + Halda (23 Oct):** this was on all four nodes with Qwen3-32B Q8_0.
  - At this engine's own memory reserves, prima.cpp was 12 % faster and used 6 % less energy.
  - Given Halda's memory budget on the laptop, this engine was 3.5 % faster, with 3.5 % less energy.
- **A Raspberry Pi 5 network stall (3 Nov):** pooled serving hung because the Pi 5's network driver (macb), with hardware
  TCP segmentation offload on, held RPC replies it had already reported as sent. With TSO off, three of three rounds held
  (`testbed/results/pi5_tx_stall_20261103/NOTE.md`).

## What changed since the first release

This release replaces the first one (v2026.11.06, 6 November 2026), which is no longer available here.

- **The four-node evaluation now has 10 model configurations and 48 placements** (11 and 52 before). One configuration was
  withdrawn, and runs that had not been measured in full were taken out. The figures derived from the evaluation were
  recomputed: the median prediction error is 3.8 % (3.9 % before), and the speed and energy ranges above did not change.
- **Corrected:** `testbed/benchmarks.md` said that every configuration of that evaluation had four requests a round.
  TinyLlama's five had four of 96 tokens; the five larger models had two of 64.
- **New: the Jetson Nano on a 5 V / 4 A barrel supply** (16 Dec). Its registered tests all hold. Speed stayed within 1.84 % of
  the micro-USB rows, and it drew 1.7–3.2 % less at the wall under load.
- **New: rented machines** (Google Cloud, 20–21 Nov), at the same llama.cpp pin. They give time, throughput and rental price only,
  and are kept apart from the wall-metered energy data.
- **`verify` covers 318 checks,** the December session included. `verify_parallel.py` runs them side by side.

## What is here

| Path | What it is |
|---|---|
| `testbed/README.md` | Start here for the cluster: how it runs and where everything is |
| `testbed/REPRODUCE.md` | How to reproduce, at three levels: re-derive, re-run on boards, reuse the data |
| `testbed/benchmarks.md` | The record: the studies, with their verdicts as found |
| `testbed/models.md` | Every model file, pinned by upstream revision and SHA-256 |
| `testbed/dataset/` | The registrations (`*predictions*.json`, read-only, each pinning its inputs by SHA-256), the characterisation dataset, and the link and memory measurements |
| `testbed/results/` | The runs' raw output (logs, power at 5 Hz, throttle polls) and their scores |
| `testbed/scripts/`, `testbed/tests/`, `testbed/patches/` | The harness, the planner (`predict_pool.py`), the scorers, their tests, and the patches applied at the pin |
| `ThinkPad/`, `Pi5/`, `Pi4/`, `Jetson/` | Per-node scripts, configuration, docs and tests (`ThinkPad/config/cluster.json` defines the cluster) |
| `.handoff/assets/{pd-2026-09-29,placement-2026-09-30,prima-2026-09-30,qr3-2026-09-30}/` | Four scorer folders that `reproduce.py verify` runs |
| `laptop_home/logs/` | The laptop's `~/logs`: its llama-server and rpc-server logs, from which the A/B scorers read each arm-run's server log |
| `laptop_home/.cache/heteroserve-models/README.txt` | The model files `verify` reads: named and pinned, not shipped |
| `make_release.py` | The script that built this folder from the project |
| `READ_ONLY_FILES.txt` | The files that are read-only in the record (the registrations and a few others) |

Left out:
- the working journal (it names personal accounts); `testbed/benchmarks.md` is the public record;
- backups, the project's documents (thesis, reports, paper) and the planning notes;
- the logs of the overnight run chains and of earlier verification runs. Each study's own folder has its raw output;
- the cloud runs built from an unpinned llama.cpp. No result uses them (`testbed/results/gcp_20261120_ext/VETTED.md` names
  them).

## Re-derive every published result (no boards needed)

Tested with Python 3.14.4 and numpy 2.3.5. Some node scripts also use `lxml`, `matplotlib` and `pyserial`.

1. Git doesn't keep read-only modes, and `verify` checks that every registration is read-only. After cloning, make the
   224 files listed in `READ_ONLY_FILES.txt` read-only again:

   ```bash
   while IFS= read -r f; do chmod a-w "$f"; done < READ_ONLY_FILES.txt
   ```

2. Download the model files that `laptop_home/.cache/heteroserve-models/README.txt` names, each at its pinned revision.
   Two go in that folder. The three hybrid models go in `laptop_home/models/`.
3. From this folder, run:

   ```bash
   HOME=$PWD/laptop_home PYTHONUSERBASE=$(python3 -m site --user-base) python3 testbed/scripts/reproduce.py verify
   ```

   It takes about an hour on the project laptop. `testbed/scripts/verify_parallel.py`, called the same way without `verify`,
   runs the same checks six at a time, in about 20 minutes.

It re-runs every scorer on scratch copies of the raw data and compares each published value. From a fresh clone of this
repository, with step 1 done and all five model files in place, `verify_parallel.py` gave **318 checks, 0 failing**, with the
record untouched (26 December 2026).

The rented-machine runs are not covered. Their figures are in `testbed/results/gcp_20261120/SUMMARY.md` and
`testbed/results/gcp_20261120_ext/VETTED.md`, beside the raw logs.

Without the three hybrid models, the check of `testbed/dataset/hybrid_shapes_20261101.json` is skipped. Without the two
other files, two checks report an error. Every other check stands.

Notes on the command:
- `HOME` points the scorers at the laptop's logs and model cache, as they were when the results were scored.
- `PYTHONUSERBASE` keeps your own installed packages visible.
- Paths under a home folder are compared relative to it, so the different `HOME` is not a difference.

`reproduce.py export` writes the CSVs: software version, settings, temperatures and time per run. `reproduce.py manifest`
pins the files by SHA-256 (`testbed/dataset/MANIFEST.json`, 2,206 files).

## Re-run on hardware

See `testbed/REPRODUCE.md`. Each study has three steps, each a script:
1. register: a read-only prediction file, written before anything runs;
2. run: a session under `systemd-run`;
3. score: HOLDS or FAILS for each registered test.

Boards of the same model can differ: the replacement Pi 5 decoded 5–15 % slower than the original as delivered. Characterise
your own boards first.

## Licence

- **Code** (`*.py`, `*.sh`, the patches, configuration, tests and service files): the MIT licence, in `LICENSE`.
- **Data and documentation** (`testbed/dataset/`, `testbed/results/`, `testbed/energy/`, `laptop_home/logs/` and the
  Markdown documents): Creative Commons Attribution 4.0 International (CC BY 4.0), in `LICENSE-DATA`.

The patches in `testbed/patches/` modify llama.cpp and prima.cpp, which keep their own licences. The model files are not
included; each keeps its publisher's licence.

## What was changed for publication

The home Wi-Fi network names, the routers' MAC addresses and the Google Cloud project's name and number were replaced, in
91 files, with placeholders. The networks read `WIFI-A` to `WIFI-E`, the routers' MACs `02:00:00:00:00:01`–`06`, the
cloud project `gcp-project` and `000000000000`. Public Wi-Fi maps can turn a network name or a router's MAC into a location.

Two kinds of SHA-256 no longer match their files:
- `testbed/energy/strip.json` is one of the changed files. The 21 registrations that pin it by SHA-256 pin the original,
  which the author keeps.
- Two registrations, `energy_predictions_20261005.json` and `energy_predictions_20261005b.json`, had a network name in a
  note. `testbed/energy.md`, `testbed/dataset/README.md` and the log of the verify run in the project folder
  (`testbed/results/verify_full_20261226.log`) quote their original hashes.

No other file of the record was edited, apart from `testbed/dataset/MANIFEST.json`, regenerated for this release. Private
(192.168.x.x) addresses, device MAC addresses and user names are as recorded. They mean nothing outside the home network.

## Citing

`CITATION.cff` has the details; GitHub shows them under "Cite this repository".

Aussadawut Phathong, *HeteroServe: code and data*, KMITL senior project CE69-43, release v2026.12.26, 26 December 2026.
https://github.com/CEaussadawut/HeteroServe
