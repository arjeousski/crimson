#!/usr/bin/env python3
"""Extract serving-parity env from a live backend process.

Usage: env_parity.py <pid> <out-env-file> [out-cmdline-file]

Captures the serving-relevant env prefixes (PF_*, MOE_*, CKPT*, AMD_*,
KV_*, SPARSE*, plus LD_PRELOAD/MALLOC_CONF when present) into a
shell-sourceable KEY=VAL file for standalone arm spawns, and the cmdline
for reference (flags are suite-specific by design — never replay blindly).
"""
import sys

KEEP_PREFIXES = ("PF_", "MOE_", "CKPT", "AMD_", "KV_", "SPARSE")
KEEP_EXACT = ("LD_PRELOAD", "MALLOC_CONF")


def main() -> int:
    pid = sys.argv[1]
    out_env = sys.argv[2]
    out_cmd = sys.argv[3] if len(sys.argv) > 3 else None
    env = open(f"/proc/{pid}/environ", "rb").read().decode(errors="replace").split("\0")
    keep = [e for e in env if "=" in e and (e.split("=", 1)[0].startswith(KEEP_PREFIXES) or e.split("=", 1)[0] in KEEP_EXACT)]
    with open(out_env, "w") as f:
        for e in sorted(keep):
            f.write(e + "\n")
    print(f"wrote {len(keep)} vars -> {out_env}")
    if out_cmd:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="replace").replace("\0", " ")
        with open(out_cmd, "w") as f:
            f.write(cmd + "\n")
        print(f"cmdline -> {out_cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
