#!/usr/bin/env python3
"""Offline analysis of MOE_PREFIX_SKEW probe logs (XT67/XT77 lineage).

Answers, from captured per-request touch histograms alone:
  1. Spill order: per-layer distinct/touch totals, sparsest first
     (compare against SPARSE_SPILL_ORDER in weights/plan.rs).
  2. Pin tables: aggregate top-K experts per cold layer, coverage curves.
  3. Kept-pair choice: under a base-slot budget, which layers to ring-keep
     (fully resident, 256 slots each) + how to spend the remaining pin slots
     by greedy marginal coverage. Compares against the implicit current
     choice (last two spilled layers by index + the shipped 34/33 table).

Input: probe stderr logs containing `MOE_PREFIX_SKEW:` lines, e.g.
    python3 bench/analyze_skew.py ~/xt-probes/xt67-prefix-*/probe.log
One file = one workload window; per-file rankings are printed when >1 file.

Also accepts `--round-log` JSONL (one line per round): per-request sums of
`moe_miss_ids` form the histograms. NOTE the semantics change: coverage then
means "share of miss events the allocation would have prevented", which is
the pin-relevant quantity for live traffic — but misses are a biased sample
(resident experts hit invisibly), so tables derived this way target
repeatedly-missing experts, not raw touch frequency.

Caveats carried from the probe itself (moe_prefix_skew.rs):
  - total=0 rows are mid-request chunk boundaries, skipped.
  - kept=1 (ring-kept) rows are freq-delta distorted by the per-registration
    reseed; their per-expert distributions are approximate. Cold (kept=0)
    rows are decision-grade. The optimizer uses cold rows for pin ranking
    and treats kept-layer curves as estimates.
  - decay-halved windows distort absolute counts; shares/rankings stay robust.

Defaults model serving geometry: 579 base slots, ring-keep = 2 layers.
"""
import argparse
import re
import sys
from collections import defaultdict

LINE = re.compile(
    r"MOE_PREFIX_SKEW: layer=(\d+) kept=(true|false) total=(\d+) distinct=(\d+).*?nz=\[([^\]]*)\]"
)
KS = (8, 16, 34, 52, 64, 105, 128, 192, 256)


def parse_jsonl(paths):
    """Yield probe-shaped rows from --round-log JSONL, one per (request, layer).

    Requests are grouped by the `t` timestamp `write_rounds` stamps per request.
    """
    import json
    from collections import Counter

    for path in paths:
        reqs = {}
        order = []
        with open(path, errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                ids = rec.get("moe_miss_ids") or []
                if not ids:
                    continue
                key = (path, rec.get("t"))
                if key not in reqs:
                    reqs[key] = defaultdict(Counter)
                    order.append(key)
                for layer, expert in ids:
                    reqs[key][int(layer)][int(expert)] += 1
        for key in order:
            for layer, hist in sorted(reqs[key].items()):
                yield key[0], layer, False, sum(hist.values()), len(hist), dict(hist)


def parse(paths):
    """Yield (source, layer, kept, total, header_distinct, {expert: touches})."""
    text_paths = []
    for path in paths:
        with open(path, errors="replace") as f:
            head = f.readline()
        if head.lstrip().startswith("{"):
            yield from parse_jsonl([path])
        else:
            text_paths.append(path)
    for path in text_paths:
        with open(path, errors="replace") as f:
            for line in f:
                m = LINE.search(line)
                if not m:
                    continue
                layer, kept, total, distinct, nz = m.groups()
                total = int(total)
                if total == 0:
                    continue  # chunk-boundary row: no decode ran
                hist = {}
                for tok in nz.split(","):
                    if ":" in tok:
                        e, c = tok.split(":", 1)
                        hist[int(e)] = int(c)
                yield path, int(layer), kept == "true", total, int(distinct), hist


def build_requests(rows):
    """Group rows into per-request working sets.

    Rows arrive once per layer per prefill boundary, in file order; the k-th
    nonzero row for a layer belongs to that layer's k-th decoded request.
    Returns [{layer: (hist_or_None, header_distinct)}] in encounter order.
    Kept-layer histograms are reseed-distorted, so only their header distinct
    counts are used downstream.
    """
    counters = defaultdict(int)
    reqs = {}
    order = []
    for src, layer, kept, _total, distinct, hist in rows:
        key0 = (src, layer)
        idx = counters[key0]
        counters[key0] += 1
        key = (src, idx)
        if key not in reqs:
            reqs[key] = {}
            order.append(key)
        reqs[key][layer] = (None if kept else hist, distinct)
    return [reqs[k] for k in order]


def aggregate(rows):
    """rows -> (cold_hist, kept_hist, totals) dicts keyed by layer."""
    cold, kept, totals = defaultdict(lambda: defaultdict(int)), {}, defaultdict(int)
    kept_hist = defaultdict(lambda: defaultdict(int))
    for _src, layer, is_kept, total, _distinct, hist in rows:
        totals[layer] += total
        tgt = kept_hist if is_kept else cold
        for e, c in hist.items():
            tgt[layer][e] += c
    return cold, kept_hist, totals


def ranked(hist):
    return sorted(hist.items(), key=lambda kv: (-kv[1], kv[0]))


def coverage(hist, k):
    tot = sum(hist.values())
    if not tot:
        return 0.0
    return sum(c for _e, c in ranked(hist)[:k]) / tot


def greedy_pins(hists, budget):
    """Spend `budget` pin slots over layers {layer: hist} by marginal coverage.

    Returns (allocation {layer: [experts]}, covered touches)."""
    order = {il: [e for e, _c in ranked(h)] for il, h in hists.items()}
    idx = defaultdict(int)
    alloc = defaultdict(list)
    covered = 0
    for _ in range(budget):
        best_layer, best_gain = None, 0
        for il, h in hists.items():
            i = idx[il]
            if i < len(order[il]) and h[order[il][i]] > best_gain:
                best_layer, best_gain = il, h[order[il][i]]
        if best_layer is None:
            break
        alloc[best_layer].append(order[best_layer][idx[best_layer]])
        idx[best_layer] += 1
        covered += best_gain
    return dict(alloc), covered


def evaluate(cold, kept_hist, totals, layers, kept_pair, budget_slots):
    """Estimated decode touches covered at decode start for a kept-pair choice.

    Kept layers count all their touches (fully resident); pin budget =
    budget_slots - 256*len(kept_pair) spent greedily over the rest. Kept
    layers without cold rows fall back to their (approximate) kept hist.
    """
    hists = {}
    for il in layers:
        if il in kept_pair:
            continue
        hists[il] = cold.get(il) or kept_hist.get(il) or {}
    pin_budget = max(0, budget_slots - 256 * len(kept_pair))
    _alloc, covered_pins = greedy_pins(hists, pin_budget)
    covered_kept = sum(totals[il] for il in kept_pair)
    return covered_kept + covered_pins, _alloc


def churn_metrics(requests, kept_pair, alloc, ext_slots):
    """Per-request miss estimates for the non-kept layers (XT76 churn view).

    compulsory = distinct experts touched but not pin-resident (first-touch
    misses). overflow = distinct experts that cannot simultaneously fit the
    shared extension pool after pins — those churn (evict + retouch) within
    the request, so their true miss count is >= overflow. A layer with a
    broad working set (high distinct) thrashes when not ring-kept; static
    coverage alone does not price that. Returns (mean_compulsory, mean_overflow).
    """
    comp_total = over_total = 0.0
    n = 0
    for req in requests:
        distinct_sum = pinned_sum = 0
        for layer, (hist, distinct_hdr) in req.items():
            if layer in kept_pair:
                continue
            pinned = alloc.get(layer, [])
            if hist is not None:
                distinct = len(hist)
                overlap = len(set(hist) & set(pinned))
            else:  # kept-approx row: header distinct only
                distinct = distinct_hdr
                overlap = min(distinct, len(pinned))
            distinct_sum += distinct
            pinned_sum += overlap
        if distinct_sum == 0:
            continue
        comp_total += distinct_sum - pinned_sum
        over_total += max(0, distinct_sum - pinned_sum - ext_slots)
        n += 1
    if n == 0:
        return 0.0, 0.0
    return comp_total / n, over_total / n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+", help="probe logs with MOE_PREFIX_SKEW lines")
    ap.add_argument("--slots", type=int, default=579, help="base pool slots (serving 579)")
    ap.add_argument("--ring", type=int, default=2, help="ring-kept layers (serving 2)")
    ap.add_argument("--ext", type=int, default=142, help="shared extension slots (serving ~142)")
    ap.add_argument("--layer-ms", type=float, default=16.6,
                    help="mean prefill compute per layer at 2048-token chunks (ms); "
                         "680 ms shallow chunk / 41 layers")
    ap.add_argument("--copy-mib", type=float, default=425.0,
                    help="ring copy size per spilled layer (MiB; 256 experts x ~1.66 MiB)")
    args = ap.parse_args()

    all_rows = list(parse(args.logs))
    if not all_rows:
        sys.exit("no nonzero MOE_PREFIX_SKEW rows found")
    cold, kept_hist, totals = aggregate(all_rows)
    layers = sorted(totals)
    print(f"rows={len(all_rows)} layers={layers}")
    for src in dict.fromkeys(r[0] for r in all_rows):
        per = [r for r in all_rows if r[0] == src]
        _c, _k, t = aggregate(per)
        order = sorted(t, key=lambda il: (sum(1 for v in (_c.get(il) or _k.get(il, {})) if v > 0), il))
        print(f"  {src}: sparsest-first distinct order = {order}")

    print("\nper-layer aggregate (cold rows decision-grade; kept rows approximate):")
    print("layer  touches distinct  top34%  top64%  top105%  top192%")
    for il in layers:
        h = cold.get(il)
        tag = ""
        if h is None:
            h = kept_hist.get(il, {})
            tag = " (kept-approx)"
        tot = sum(h.values())
        distinct = sum(1 for v in h.values() if v > 0)
        cov = " ".join(f"{coverage(h, k):6.1%}" for k in (34, 64, 105, 192))
        print(f"L{il:<3} {tot:>8} {distinct:>8}  {cov}{tag}")

    print("\nkept-pair evaluation (budget=%d slots, ring=%d, ext=%d):" % (args.slots, args.ring, args.ext))
    import itertools

    requests = build_requests(all_rows)
    results = []
    for pair in itertools.combinations(layers, args.ring):
        cov, alloc = evaluate(cold, kept_hist, totals, layers, set(pair), args.slots)
        comp, over = churn_metrics(requests, set(pair), alloc, args.ext)
        results.append((cov, pair, alloc, comp, over))
    results.sort(reverse=True)
    grand = sum(totals.values())
    current = tuple(layers[-args.ring:]) if args.ring else ()
    print("  static coverage ranks by covered touches; churn columns are per-request means")
    for cov, pair, alloc, comp, over in results:
        mark = "  <-- current (last-by-index)" if pair == current else ""
        pins = {il: len(v) for il, v in sorted(alloc.items())}
        print(f"  keep {pair}: covered {cov}/{grand} ({cov/grand:.1%}) "
              f"miss/req~{comp:.0f} overflow/req~{over:.0f} pins={pins}{mark}")

    # DMA spacing: ring slot r serves layers r, r+2, ... in execution order; a
    # layer's copy can only start when its slot's previous layer finishes, so the
    # head start is the compute time of the layers in between (reuse distance).
    print("\nring-copy DMA spacing by candidate spill set (sorted execution order):")
    print(f"  (copy {args.copy_mib:.0f} MiB/layer; head start = distance layers x {args.layer_ms} ms)")
    # Candidates: the current set, spill-order prefixes, and single swaps of one
    # member for a next-in-order layer. Coverage/churn for swapped-in layers is
    # unknown (no histograms) -- this section prices spacing only.
    spill_order = [19, 24, 20, 15, 27, 16, 10, 31, 6, 28, 7, 32, 25, 33, 34]
    cand_set = {tuple(sorted(layers))}
    cand_set.add(tuple(sorted(spill_order[:len(layers)])))
    for out in layers:
        for inn in spill_order[len(layers):]:
            cand_set.add(tuple(sorted([x for x in layers if x != out] + [inn])))
    rows = []
    for cs in cand_set:
        dists = [cs[i + 2] - cs[i] for i in range(len(cs) - 2)] if len(cs) > 2 else []
        rates = [args.copy_mib / (d * args.layer_ms / 1000) / 1024 for d in dists]
        rows.append((max(rates) if rates else 0.0, cs, dists, rates))
    for worst, cs, dists, rates in sorted(rows)[:8]:
        print(f"  spill {cs}: reuse {dists} -> DMA needed "
              f"{['%.1f' % r for r in rates]} GB/s (worst {worst:.1f}; kept {cs[-args.ring:] if args.ring else ()})")

    print("\ngreedy pin table (aggregate, cold layers only):")
    _a, _c = greedy_pins({il: cold[il] for il in cold}, 105)
    for il in sorted(_a):
        print(f"  L{il}: {_a[il]}")


if __name__ == "__main__":
    main()
