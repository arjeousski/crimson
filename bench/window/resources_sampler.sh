#!/usr/bin/env bash
# RAM/VRAM sampler for windows: appends "<epoch>,<memavail_kb>,<vram_used>" to
# resources.csv every ${SAMPLE_S:-5}s until killed. VRAM column is the sum over
# AMD cards (sysfs), empty on machines without it.
set -u
OUT=${1:?resources.csv path}
SAMPLE_S=${SAMPLE_S:-5}
echo "epoch,memavail_kb,vram_used_bytes" > "$OUT"
while true; do
  AVAIL=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  VRAM=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | awk '{s+=$1} END {print s+0}')
  echo "$(date +%s),$AVAIL,$VRAM" >> "$OUT"
  sleep "$SAMPLE_S"
done
