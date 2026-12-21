#!/usr/bin/env bash
# Standard window arm runner (see bench/WINDOWS.md).
#
# Usage: run_arm.sh <windowdir> <arm> <binary> <envfile> <driver-cmd> [driver-args...]
#   <envfile>   shell-sourceable KEY=VAL (from env_parity.py, plus arm overrides)
#   GATE_PATTERN env (optional): regex that must appear in server.log after the
#                driver runs, else the arm FAILS (liveness proof — XT72.6 lesson)
#   PORT env (optional): standalone port, default 5805
#
# Spawns the binary standalone on $PORT with parity env, waits for readiness
# (health "status" + warmup hello — deferred load: /health loaded=false is
# normal until first request), runs the driver, kills by port, waits for VRAM
# to drain. Caller owns: precache phase, verdict, main restore. No state is
# kept between arms.
set -euo pipefail

WIN=${1:?windowdir}
ARM=${2:?arm}
BIN=${3:?binary}
ENVFILE=${4:?envfile}
shift 4
PORT=${PORT:-5805}
ts(){ echo "[$(date +%H:%M:%S)] $*"; }
ARM_DIR="$WIN/$ARM"
mkdir -p "$ARM_DIR"

set -a
# shellcheck disable=SC1090
source "$ENVFILE"
set +a

sha256sum "$BIN" | cut -c1-16 > "$ARM_DIR/bin-sha.txt"
echo "arm=$ARM port=$PORT bin=$BIN sha=$(cat "$ARM_DIR/bin-sha.txt")" >> "$WIN/plan.txt"

"$BIN" --ctx 262144 --kv q8 --spec 2 \
  --mmproj "$HOME/models/Qwen4-35B-A3B/mmproj-BF16.gguf" \
  --park-budget 10 --kv-hot 65536 \
  --host 127.0.0.1 --port "$PORT" > "$ARM_DIR/server.log" 2>&1 &
SRV=$!
trap 'kill "$SRV" 2>/dev/null || true' EXIT

# Readiness: bound + answering, then a tiny warmup (load completes then).
deadline=$(( $(date +%s) + 300 ))
until curl -fsS -m 5 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"status"'; do
  if [ "$(date +%s)" -gt "$deadline" ]; then
    echo "FAIL: server not ready within 300s (arm $ARM)" | tee "$ARM_DIR/gate.txt"
    exit 1
  fi
  sleep 5
done
curl -fsS -m 120 "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json; charset=utf-8' \
  -d '{"model":"amd-engine","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"chat_template_kwargs":{"enable_thinking":false}}' \
  > "$ARM_DIR/warmup.json" || true
ts "arm $ARM ready (health + warmup hello done)"

set +e
ts "arm $ARM driver start"
"$@" 2>&1 | tee "$ARM_DIR/driver.log"
DRIVER_RC=${PIPESTATUS[0]}
ts "arm $ARM driver done rc=$DRIVER_RC"
set -e
echo "driver rc=$DRIVER_RC" >> "$ARM_DIR/gate.txt"

# Liveness gate: the mechanism under test must visibly fire.
if [ -n "${GATE_PATTERN:-}" ]; then
  if grep -qE "$GATE_PATTERN" "$ARM_DIR/server.log"; then
    echo "gate PASS: /$GATE_PATTERN/" | tee -a "$ARM_DIR/gate.txt"
  else
    echo "gate FAIL: pattern /$GATE_PATTERN/ absent in server.log" | tee -a "$ARM_DIR/gate.txt"
    kill "$SRV" 2>/dev/null || true
    exit 2
  fi
fi

# Kill by port (bracket-safe), then wait for VRAM drain before the next arm.
ts "arm $ARM killing backend by port"
BPID=$(ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oP 'pid=\K[0-9]+' | head -1 || true)
[ -n "$BPID" ] && kill "$BPID" 2>/dev/null || true
deadline=$(( $(date +%s) + 60 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  USED=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1 || echo 0)
  [ "$USED" -lt 1073741824 ] && break
  sleep 3
done
ts "arm $ARM done (VRAM ${USED:-?} bytes)"
trap - EXIT
exit "$DRIVER_RC"
