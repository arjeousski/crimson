#!/usr/bin/env bash
# Standard window teardown: restore live serving from the saved rollback
# binary, respawn via swap, verify identity + health + a smoke request.
#
# Usage: restore_main.sh <windowdir> <expected-sha-prefix>
# Env: ROLLBACK_BIN (default: <windowdir>/rollback-bin), SMOKE_MODEL (default amd-engine)
set -euo pipefail

WIN=${1:?windowdir}
EXPECT=${2:?expected sha prefix}
ROLLBACK=${ROLLBACK_BIN:-"$WIN/rollback-bin"}
SMOKE_MODEL=${SMOKE_MODEL:-amd-engine}

[ -f "$ROLLBACK" ] || { echo "FAIL: rollback binary missing: $ROLLBACK"; exit 1; }
SHA=$(sha256sum "$ROLLBACK" | cut -c1-16)
case "$SHA" in "$EXPECT"*) ;;
  *) echo "FAIL: rollback sha $SHA does not match expected prefix $EXPECT"; exit 1 ;;
esac

TARGET="$HOME/AMD-XTX-Qwen4-Engine/target/release/crimson-server"
rm -f "$TARGET"
cp "$ROLLBACK" "$TARGET"
echo "restored $SHA" > "$WIN/restore-smoke.json"

# Kill the backend by port; swap respawns it from the restored binary.
BPID=$(ss -ltnp 2>/dev/null | grep ':5806 ' | grep -oP 'pid=\K[0-9]+' | head -1 || true)
[ -n "$BPID" ] && kill "$BPID" 2>/dev/null || true
sleep 3

# Trigger respawn + warm load via a smoke request (deferred load: allow minutes).
curl -fsS -m 300 "http://127.0.0.1:8080/v1/chat/completions" \
  -H 'Content-Type: application/json; charset=utf-8' \
  -d "{\"model\":\"$SMOKE_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2000,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
  >> "$WIN/restore-smoke.json" || { echo "FAIL: smoke request failed"; exit 1; }

sleep 2
BPID=$(pgrep -f 'crimson-serve[r]' | head -1)
[ -n "$BPID" ] || { echo "FAIL: no backend after respawn"; exit 1; }
ACTUAL=$(sha256sum "/proc/$BPID/exe" | cut -c1-16)
case "$ACTUAL" in "$EXPECT"*) ;;
  *) echo "FAIL: running sha $ACTUAL != expected $EXPECT"; exit 1 ;;
esac
curl -fsS -m 10 http://127.0.0.1:5806/health | grep -q '"loaded":true' || { echo "FAIL: backend not loaded"; exit 1; }
echo "OK: pid=$BPID sha=$ACTUAL healthy" | tee -a "$WIN/restore-smoke.json"
