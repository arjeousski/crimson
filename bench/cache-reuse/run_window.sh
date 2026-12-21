#!/usr/bin/env bash
# Cache-reuse test — window wrapper: GPU lock -> stderr capture -> resource sampler ->
# replay workflows -> health checks between -> analyzer verdict.
# Usage: run_window.sh                 (default: fast1 fast2 — ~4-5 min budget loop)
#        run_window.sh w1 w2 w3        (deep mode; pair with REPLAY_MAX_TURNS=35
#                                       REPLAY_SLOTS=0,1,2,3 REPLAY_PACING_MIN=3
#                                       REPLAY_PACING_MAX=10)
# Env:   REPLAY_GUARD_GIB=3  FIXTURES=/tmp/fixtures.json  SCRIPTS=<dir of these scripts>
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SCRIPTS=${SCRIPTS:-$HERE}
WFS=${*:-fast1 fast2}
GUARD=${REPLAY_GUARD_GIB:-3}
TURNS=${REPLAY_MAX_TURNS:-12}
PMIN=${REPLAY_PACING_MIN:-1}
PMAX=${REPLAY_PACING_MAX:-2}
RSLOTS=${REPLAY_SLOTS:-0,1}
SEQF=${REPLAY_SEQ_FLAG:---seq}
FIX=${FIXTURES:-/tmp/.tmp-xt83v3-fixtures.json}
TS=$(date +%Y%m%d-%H%M%S)
W=$HOME/xt-probes/cache-reuse-$TS
mkdir -p "$W"
echo "== cache-reuse window $W (workflows: $WFS, guard ${GUARD}GiB)"
bash $HOME/xt-probes/gpu-window.sh acquire "cache-reuse-$TS" || { echo "LOCK-BUSY: aborting"; exit 1; }
CAP=""; SAMPLER=""
trap 'kill ${CAP:-} ${SAMPLER:-} 2>/dev/null || true; bash $HOME/xt-probes/gpu-window.sh release' EXIT

PID0=$(ss -ltnp "sport = :5806" 2>/dev/null | grep -oP "pid=\K[0-9]+" | head -1 || true)
echo "pre: pid ${PID0:-none} sha $(sha256sum /proc/${PID0:-/proc/self}/exe 2>/dev/null | cut -c1-16 || echo '?')"
curl -s http://127.0.0.1:5806/health | tee "$W/health-pre.json"; echo

curl -s -m 120 -H "Content-Type: application/json; charset=utf-8" \
  -d '{"model":"amd-engine","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"chat_template_kwargs":{"enable_thinking":false}}' \
  http://127.0.0.1:8080/v1/chat/completions > "$W/precache.json" 2>&1 || true

MID="amd-engine%2FQwen4-35B-A3B-GGUF%3AUD-IQ4_XS"
curl -sN -m 7200 -H "Accept: text/event-stream" "http://127.0.0.1:8080/logs/stream/$MID" > "$W/stderr.log" 2>&1 &
CAP=$!
( while true; do
    echo "$(date +%s) $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) $(awk '/MemAvailable/{print $2}' /proc/meminfo)"
    sleep 20
  done ) > "$W/resources.csv" 2>&1 &
SAMPLER=$!

for WF in $WFS; do
    echo "== workflow $WF start $(date '+%H:%M:%S')"
    python3 "$SCRIPTS/replay_test.py" --fixtures "$FIX" --out-dir "$W" --workflows "$WF" \
        --guard-gib "$GUARD" --max-turns "$TURNS" --pacing-min "$PMIN" \
        --pacing-max "$PMAX" --slots "$RSLOTS" $SEQF 2>&1 | tee "$W/driver-$WF.log"
    PIDM=$(ss -ltnp "sport = :5806" 2>/dev/null | grep -oP "pid=\K[0-9]+" | head -1 || true)
    echo "== workflow $WF end $(date '+%H:%M:%S'); pid=$PIDM ram_avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
    if [ -z "$PIDM" ]; then echo "SERVING-DOWN after $WF — aborting remaining workflows"; break; fi
    echo "== health: $(curl -s -m 10 http://127.0.0.1:5806/health || true)"
    sleep 10
done

kill $CAP 2>/dev/null || true; CAP=""
kill $SAMPLER 2>/dev/null || true; SAMPLER=""
sleep 2
PID1=$(ss -ltnp "sport = :5806" 2>/dev/null | grep -oP "pid=\K[0-9]+" | head -1 || true)
echo "post: pid ${PID1:-none} sha $(sha256sum /proc/${PID1:-/proc/self}/exe 2>/dev/null | cut -c1-16 || echo '?')"
if [ "$PID0" != "$PID1" ]; then echo "WARNING: serving restarted during window ($PID0 -> $PID1)"; else echo "serving pid stable (${PID0:-?}) — no restart"; fi
echo "== stderr.log: $(wc -c < "$W/stderr.log") bytes, shelf lines: $(grep -ac 'shelf:' "$W/stderr.log" || true)"
python3 "$SCRIPTS/analyze_replay.py" --window-dir "$W" | tee "$W/verdict.txt"
echo "== window complete: $W"
