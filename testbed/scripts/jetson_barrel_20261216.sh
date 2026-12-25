#!/bin/bash
# The Jetson Nano's 5 V / 4 A barrel-supply validation (2026-12-16), registered in
# testbed/dataset/jetson_barrel_predictions_20261216.json (register_jetson_barrel_20261216.py, run FIRST).
# From the repo root on the laptop, AFTER the registration, with the cluster otherwise idle:
#     systemd-run --user --unit heteroserve-jbarrel --collect -p WorkingDirectory=$PWD systemd-inhibit --what=sleep:idle \
#         --why="HeteroServe Jetson barrel study" bash testbed/scripts/jetson_barrel_20261216.sh
# Knobs: PHASES="timing p1 p2" (default all, in that order); DRY_RUN=1 prints every command and touches nothing
# (no ssh, no strip; output under this script's dir); REG=<path> overrides the registration (dry runs only).
# Steps (each logs "STEP <n> <name> rc=<rc> dir=<dir>" and appends to steps.tsv; it stops at the first failure):
#   T1..T6 jetson_bench_tinyllama.sh -r 5 pp512/tg128: Q4_K_M vulkan+cpu, Q4_K_M cuda (SKIP if no build_info_cuda.json),
#          Q4_0, Q8_0, Q3_K_M, Q6_K vulkan. Run detached on the board, polled by bench.done, collected with its summary.
#   E1     energy_phase_run.py outlet 1 "jetson", --require-guard --jetson-clocks: vk Q4_K_M            (priority 1)
#   E2..E6 the same: vk Q4_0, Q8_0, Q3_K_M, Q6_K, then cpu Q4_K_M ('-ngl 0 -dev none')               (priority 2)
#   each energy run: the guard log's lines for its span + the board/laptop clock offset are kept in its dir, then
#   score_energy_phase_run.py against its own registration. Last: score_jetson_barrel_20261216.py scores the session.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${HETEROSERVE_ROOT:-/mnt/data/KMITL/Final/HeteroServe}
[ -d "$HERE/../../testbed/dataset" ] && ROOT=$(cd "$HERE/../.." && pwd)
cd "$ROOT" || exit 2
DRY=${DRY_RUN:-0}
PHASES=${PHASES:-timing p1 p2}
PIN=b23701f77d47dad9de834d59ebfcbe25c9e8b46f
REG=${REG:-testbed/dataset/jetson_barrel_predictions_20261216.json}
STAMP=$(date +%Y%m%d_%H%M%S)
if [ "$DRY" = 1 ]; then OUT=$HERE/dryrun_out/jetson_barrel_session_$STAMP
else OUT=testbed/results/jetson_barrel_session_$STAMP; [ -z "${REG##testbed/dataset/*}" ] || { echo "FATAL: REG override is for dry runs"; exit 2; }; fi
mkdir -p "$OUT/jetson"
exec > >(tee -i -a "$OUT/session.log") 2>&1
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=6"
x() { if [ "$DRY" = 1 ]; then echo "DRY: $*"; return 0; fi; "$@"; }          # every side effect goes through x
J() { if [ "$DRY" = 1 ]; then echo "DRY: ssh jetson $*" >&2; echo "${DRY_ANSWER:-}"; return 0; fi; $SSH jetson "$@"; }
regq() { python3 -c "import json,sys; r=json.load(open('$REG')); print(eval(sys.argv[1]))" "$1"; }

echo "########## $(date -Is) Jetson barrel-supply validation -> $OUT (phases: $PHASES, dry=$DRY)"
[ -f "$REG" ] && [ ! -w "$REG" ] || { echo "FATAL: $REG missing or writable (register first)"; exit 2; }
echo "registration $REG sha256 $(sha256sum "$REG" | cut -d' ' -f1)"
echo "psu: $(regq "r['supply']['psu']")"

# ---- preflight: the board, its power state, its trees, its builds, its models -------------------------------------
if [ "$DRY" != 1 ]; then
  [ "$(J 'cut -d" " -f1 /var/lib/nvpmodel/status')" = pmode:0000 ] || { echo "FATAL: the Jetson is not in MAXN"; exit 2; }
  [ "$(J 'timedatectl status | grep -q "synchronized: yes" && echo yes')" = yes ] || { echo "FATAL: the Jetson's clock is not synchronized (the guard-log join needs it)"; exit 2; }
  [ "$(J "pgrep -f '[j]etson_power_guard' | wc -l")" -ge 1 ] || { echo "FATAL: the power guard is not running (--require-guard)"; exit 2; }
  # only the Jetson is checked: the other boards are on other outlets and may be switched off (serve_pool.sh default)
  b=$(J 'for p in llama-bench llama-cli llama-server ggml-rpc-server rpc-server; do pgrep -x $p; done | wc -l')
  [ "$b" = 0 ] || { echo "FATAL: the Jetson is busy ($b llama.cpp processes)"; exit 2; }
  [ "$(J 'git -C ~/llama.cpp rev-parse HEAD')" = $PIN ] && [ "$(J 'git -C ~/llama.cpp status --porcelain --untracked-files=no | wc -l')" = 0 ] \
    || { echo "FATAL: ~/llama.cpp is not at the pin and clean"; exit 2; }
  bi=$(J 'cat ~/heteroserve/build_info.json 2>/dev/null')
  python3 -c "import json,sys; d=json.loads(sys.argv[1]); assert d['llama_cpp_commit']=='$PIN' and d['backend']=='vulkan'" "$bi" \
    || { echo "FATAL: ~/heteroserve/build_info.json missing or not the pinned Vulkan build"; exit 2; }
  CUDA_OK=0
  bic=$(J 'cat ~/heteroserve/build_info_cuda.json 2>/dev/null')
  if python3 -c "import json,sys; d=json.loads(sys.argv[1]); assert d['llama_cpp_commit']=='$PIN' and d['backend']=='cuda'" "$bic" 2>/dev/null \
     && [ "$(J 'git -C ~/llama.cpp-cuda rev-parse HEAD 2>/dev/null')" = $PIN ] && J 'test -x ~/llama.cpp-cuda/build/bin/llama-bench'; then
    CUDA_OK=1; echo "cuda    build_info_cuda.json at the pin, patched files: $(J 'git -C ~/llama.cpp-cuda diff --name-only | wc -l')"
  else
    echo "cuda    NO pinned CUDA build (build_info_cuda.json / ~/llama.cpp-cuda): the CUDA case will be SKIPPED"
  fi
  for q in q4km q4_0 q8_0 q3km q6k; do
    f=$(regq "r['models']['$q']['file']"); h=$(regq "r['models']['$q']['sha256']")
    got=$(J "sha256sum ~/models/$f" | cut -d' ' -f1)
    [ "$got" = "$h" ] || { echo "FATAL: ~/models/$f on the Jetson hashes '$got', the pin is $h"; exit 2; }
    echo "model   $f sha256 OK"
  done
  J "echo guard: \$(tail -n 1 ~/heteroserve/logs/power-guard.log)"
else
  CUDA_OK=${DRY_CUDA_OK:-1}
fi
TRIPS0=$(J "tr -d '\\000' < ~/heteroserve/logs/power-guard.log | grep -a -c TRIP; true" | head -1)
echo "guard trips before: ${TRIPS0:-?}"
: > "$OUT/steps.tsv"

record() {  # n name rc dir
  echo "STEP $1 $2 rc=$3 dir=${4:-none} $(date -Is)"
  printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "${4:-}" >> "$OUT/steps.tsv"
}
guard_ok() {  # no new TRIP, still MAXN
  [ "$DRY" = 1 ] && return 0
  local t m
  t=$(J "tr -d '\\000' < ~/heteroserve/logs/power-guard.log | grep -a -c TRIP; true" | head -1)
  m=$(J 'cut -d" " -f1 /var/lib/nvpmodel/status')
  [ "$t" = "$TRIPS0" ] && [ "$m" = pmode:0000 ] || { echo "guard: trips $t (before $TRIPS0), mode $m"; return 1; }
}

# ---- timing rows (jetson_bench_tinyllama.sh, -r 5) ------------------------------------------------------------------
timing() {  # n quant MODE CASES
  local n=$1 q=$2 mode=$3 cases=$4 f tag env rc d i
  f=$(regq "r['models']['$q']['file']"); tag=tinyllama-$q-barrel
  if [ "$mode" = cuda ] && [ "$CUDA_OK" != 1 ]; then record "$n" "timing_${q}_cuda" SKIP ""; return 0; fi
  guard_ok || { record "$n" "timing_${q}_$mode" GUARD ""; echo "SESSION STOPPED at $n"; exit 1; }
  env="MODEL=\$HOME/models/$f TAG=$tag REPS=5 PP=512 TG=128"
  if [ "$mode" = cuda ]; then env="$env MODE=cuda BIN=\$HOME/llama.cpp-cuda/build/bin BUILDINFO=\$HOME/heteroserve/build_info_cuda.json"
  else env="$env MODE=vulkan CASES='$cases' BIN=\$HOME/llama.cpp/build/bin BUILDINFO=\$HOME/heteroserve/build_info.json"; fi
  echo "########## $(date -Is) STEP $n timing $q $mode ($cases): $env"
  J "rm -f ~/heteroserve/results/bench.done; $env setsid nohup bash ~/heteroserve/tools/jetson_bench_tinyllama.sh </dev/null >/dev/null 2>&1 &"
  rc=TIMEOUT
  for i in $(seq 1 90); do       # 90 x 60 s: the cold gate alone may wait 20 min
    [ "$DRY" = 1 ] && { rc=0; break; }
    J 'test -f ~/heteroserve/results/bench.done' && { rc=$(J 'cat ~/heteroserve/results/bench.done'); break; }
    sleep 60
  done
  d=$(J 'cat ~/heteroserve/results/LATEST')
  [ -n "$d" ] && x scp -q -r "jetson:$d" "$OUT/jetson/"
  local ld="$OUT/jetson/$(basename "${d:-none}")"
  if [ "$DRY" != 1 ] && [ -d "$ld" ]; then
    J "sed -n '${G0},\$p' ~/heteroserve/logs/power-guard.log | tr -d '\\000'" > "$ld/power-guard.slice.log"
    python3 -B testbed/scripts/summarise_jetson_bench.py "$ld" "$ld/power-guard.slice.log" > "$ld/summary.txt" 2>&1
    echo "summary rc=$?"
    bad=$(grep -E '^EXIT_.*=[1-9]' "$ld/run.log"); runs=$(grep -c '^EXIT_' "$ld/run.log")
    [ -z "$bad" ] && [ "$runs" -ge 1 ] || rc="${rc}_EXIT"
  fi
  record "$n" "timing_${q}_$mode" "$rc" "$ld"
  [ "$rc" = 0 ] || { echo "SESSION STOPPED at $n"; exit 1; }
}

# ---- energy runs ----------------------------------------------------------------------------------------------------
energy() {  # n name
  local n=$1 name=$2 q f h rp rt ba reg d a b rc
  q=$(regq "r['energy']['runs']['$name']['quant']"); f=$(regq "r['energy']['runs']['$name']['file']")
  h=$(regq "r['energy']['runs']['$name']['sha256']"); ba=$(regq "r['energy']['runs']['$name']['bench_args']")
  rp=$(regq "r['energy']['runs']['$name']['reps_pp']"); rt=$(regq "r['energy']['runs']['$name']['reps_tg']")
  reg=$(regq "r['energy']['runs']['$name']['registration']")
  guard_ok || { record "$n" "energy_$name" GUARD ""; echo "SESSION STOPPED at $n"; exit 1; }
  d=$OUT/energy_phase_jetson_barrel_${name}_$(date +%Y%m%d_%H%M%S); mkdir -p "$d"
  a=$(J 'wc -l < ~/heteroserve/logs/power-guard.log'); a=${a:-0}
  { echo "laptop_before $(date +%s.%N)"; echo "board_before $(J 'date +%s.%N')"; echo "laptop_after_ping $(date +%s.%N)"
    echo "board_tz $(J 'date +%z')"; echo "board_date $(J 'date +%F')"; echo "guard_line_from $((a + 1))"; } > "$d/guard_meta.txt"
  echo "########## $(date -Is) STEP $n energy $name"
  x python3 testbed/scripts/energy_phase_run.py --node jetson --outlet 1 --outlet-name jetson \
    --model "~/models/$f" --sha256 "$h" --pp 512:$rp --tg 128:$rt --cycles 3 --threads 4 \
    --idle-before 300 --idle-after 120 --settle 30 --gap 10 --require-guard --jetson-clocks --bench-args "$ba" --out "$d"
  rc=$?
  b=$(J 'wc -l < ~/heteroserve/logs/power-guard.log'); b=${b:-0}
  echo "guard_line_to $b" >> "$d/guard_meta.txt"
  [ "$DRY" = 1 ] || J "sed -n '$((a + 1)),${b}p' ~/heteroserve/logs/power-guard.log | tr -d '\\000'" > "$d/power-guard.slice.log"
  record "$n" "energy_$name" "$rc" "$d"
  [ "$rc" = 0 ] || { echo "SESSION STOPPED at $n"; exit 1; }
  x python3 testbed/scripts/score_energy_phase_run.py "$d" --registration "$reg" --out "$d/score.json" > "$d/score.txt" 2>&1
  echo "scored $d rc=$?"; sed -n '1,12p' "$d/score.txt"
}

case " $PHASES " in *" timing "*)
  # the bench script is installed atomically, as run_quant_campaign.sh does
  G0=$(J 'wc -l < ~/heteroserve/logs/power-guard.log'); G0=$(( ${G0:-0} + 1 ))   # the guard log is sliced, never copied whole
  x scp -q testbed/scripts/jetson_bench_tinyllama.sh jetson:heteroserve/tools/.jetson_bench_tinyllama.sh.new || { echo "FATAL: push"; exit 2; }
  J 'mv ~/heteroserve/tools/.jetson_bench_tinyllama.sh.new ~/heteroserve/tools/jetson_bench_tinyllama.sh'
  timing T1 q4km vulkan "vulkan cpu"
  timing T2 q4km cuda cuda
  timing T3 q4_0 vulkan vulkan
  timing T4 q8_0 vulkan vulkan
  timing T5 q3km vulkan vulkan
  timing T6 q6k vulkan vulkan ;; esac
case " $PHASES " in *" p1 "*) energy E1 vk_q4km ;; esac
case " $PHASES " in *" p2 "*)
  energy E2 vk_q4_0; energy E3 vk_q8_0; energy E4 vk_q3km; energy E5 vk_q6k; energy E6 cpu_q4km ;; esac

x python3 "$HERE/score_jetson_barrel_20261216.py" "$OUT" --registration "$REG"
echo "SESSION DONE $(date -Is)"
