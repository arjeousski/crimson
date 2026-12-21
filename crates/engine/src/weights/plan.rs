//! Placement of the main shard in device, BAR and optional host arenas.

use super::{BAR, HOST_ONLY, Model};
use gpu::{ALIGN, ARENA_MAX, Heap};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    /// Index into `Model::tensors()`.
    pub tensor: usize,
    pub heap: Heap,
    /// Index into the arena list of that heap's plan.
    pub arena: usize,
    pub offset: u64,
    pub bytes: u64,
}

/// Arena sizes and tensor placements; pure function of the tensor directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub placements: Vec<Placement>,
    /// (heap, size) per arena, sizes rounded up to [`ALIGN`].
    pub arenas: Vec<(Heap, u64)>,
}

impl Plan {
    pub fn bytes(&self, heap: Heap) -> u64 {
        self.arenas
            .iter()
            .filter(|a| a.0 == heap)
            .map(|a| a.1)
            .sum()
    }
}

pub fn plan(model: &Model) -> Plan {
    plan_with(model, true)
}

/// [`plan`]; with `bar` false the [`BAR`] tensors go to the device heap as well (no kernel or host code
/// depends on where a weight lives: the 1 GiB window is shared with the desktop and can be full).
pub fn plan_with(model: &Model, bar: bool) -> Plan {
    build::<false>(model, bar, 0, true)
}

/// Keep the routed matrices of the first `layers` trunk blocks in GPU-addressable host memory.
/// No change to their format or strides. The shared experts and MTP stay on the card.
pub fn plan_experts(model: &Model, bar: bool, layers: usize) -> Plan {
    serving_plan(model, bar, layers, true)
}

/// Use the same tensor set for memory admission and for the server upload.
pub fn serving_plan(model: &Model, bar: bool, layers: usize, mtp: bool) -> Plan {
    if layers == 0 {
        return build::<false>(model, bar, 0, mtp);
    }
    assert!(layers <= crate::decode::N_LAYER);
    build::<true>(model, bar, (1 << layers) - 1, mtp)
}

/// The first N entries of a measured permutation, or the normal prefix.
#[derive(Clone, Debug, Default)]
pub struct SpillOrder(Option<[usize; crate::decode::N_LAYER]>);

impl SpillOrder {
    pub fn parse(value: &str) -> Result<Self, String> {
        let mut order = [0; crate::decode::N_LAYER];
        let mut seen = [false; crate::decode::N_LAYER];
        let mut count = 0;
        for id in value.split(',') {
            let i = id
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|&i| i < seen.len())
                .ok_or("spill order needs layer IDs 0 to 39")?;
            if std::mem::replace(&mut seen[i], true) {
                return Err(format!("duplicate layer {i} in spill order"));
            }
            order[count] = i;
            count += 1;
        }
        if count != seen.len() {
            return Err("supply a complete permutation of all 40 layers".into());
        }
        Ok(Self(Some(order)))
    }

    pub fn layers(&self, n: usize) -> Vec<usize> {
        self.0
            .map_or_else(|| (0..n).collect(), |ids| ids[..n].to_vec())
    }

    pub fn plan(&self, model: &Model, bar: bool, n: usize) -> Plan {
        self.serving_plan(model, bar, n, true)
    }

    pub(crate) fn serving_plan(&self, model: &Model, bar: bool, n: usize, mtp: bool) -> Plan {
        if n == 0 || self.0.is_none() {
            return serving_plan(model, bar, n, mtp);
        }
        let mask = self.layers(n).iter().fold(0, |bits, i| bits | (1u64 << i));
        build::<true>(model, bar, mask, mtp)
    }
}

/// The fork's measured sparsest-first trunk-layer order for this model family
/// (lowest unique-expert count / highest LFU hit rate first). Shared by the
/// loader's dynamic budgeting (`plan_with_budget`) and admission's default spill
/// order so both spill the same layers instead of the lowest-numbered prefix.
pub const SPARSE_SPILL_ORDER: &[usize] =
    &[19, 24, 20, 15, 27, 16, 10, 31, 6, 28, 7, 32, 25, 33, 34];

/// Admission's default [`SpillOrder`]: [`SPARSE_SPILL_ORDER`] first, then the
/// remaining trunk layers ascending — a complete 40-layer permutation. Makes
/// `choose_serving` spill the same layers as the tuned `load_experts` geometry
/// ({15,19,20,24} at n=4) rather than [0,1,2,3]. Model-specific; other models or
/// cards pass `--spill-order` to override.
pub fn tuned_spill_order() -> SpillOrder {
    let mut order = [0usize; crate::decode::N_LAYER];
    let mut count = 0;
    for &i in SPARSE_SPILL_ORDER {
        order[count] = i;
        count += 1;
    }
    for i in 0..crate::decode::N_LAYER {
        if !SPARSE_SPILL_ORDER.contains(&i) {
            order[count] = i;
            count += 1;
        }
    }
    debug_assert_eq!(count, crate::decode::N_LAYER);
    SpillOrder(Some(order))
}
fn build<const HOST: bool>(model: &Model, bar: bool, layers: u64, mtp: bool) -> Plan {
    let ts = model.tensors();
    let mut order: Vec<usize> = (0..ts.len())
        .filter(|&i| ts[i].shard == 0 && !HOST_ONLY.contains(&ts[i].name.as_str()))
        .filter(|&i| mtp || !ts[i].name.starts_with("blk.40."))
        .collect();
    order.sort_by_key(|&i| ts[i].offset);
    let mut arenas: Vec<(Heap, u64)> = Vec::new();
    let mut placements = Vec::new();
    let heaps: &[Heap] = if HOST {
        &[Heap::Device, Heap::Bar, Heap::Host]
    } else {
        &[Heap::Device, Heap::Bar]
    };
    for &heap in heaps {
        let mut cur: Option<usize> = None;
        for &i in &order {
            let t = &ts[i];
            let h = if HOST && host_expert(&t.name, layers) {
                Heap::Host
            } else if bar && BAR.contains(&t.name.as_str()) {
                Heap::Bar
            } else {
                Heap::Device
            };
            if h != heap {
                continue;
            }
            let bytes = t.n_bytes();
            assert!(bytes <= ARENA_MAX, "{} does not fit one arena", t.name);
            let a = match cur {
                Some(a) if arenas[a].1.next_multiple_of(ALIGN) + bytes <= ARENA_MAX => a,
                _ => {
                    arenas.push((heap, 0));
                    arenas.len() - 1
                }
            };
            cur = Some(a);
            let offset = arenas[a].1.next_multiple_of(ALIGN);
            arenas[a].1 = offset + bytes;
            placements.push(Placement {
                tensor: i,
                heap,
                arena: a,
                offset,
                bytes,
            });
        }
    }
    for a in &mut arenas {
        a.1 = a.1.next_multiple_of(ALIGN);
    }
    Plan { placements, arenas }
}

fn host_expert(name: &str, layers: u64) -> bool {
    let Some((block, tensor)) = name.strip_prefix("blk.").and_then(|s| s.split_once('.')) else {
        return false;
    };
    matches!(
        tensor,
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
    ) && block
        .parse::<usize>()
        .is_ok_and(|i| i < crate::decode::N_LAYER && layers & (1 << i) != 0)
}

#[test]
fn routed_only() {
    assert!(host_expert("blk.9.ffn_up_exps.weight", 1 << 9));
    assert!(!host_expert("blk.10.ffn_up_exps.weight", 1 << 9));
    assert!(!host_expert("blk.40.ffn_down_exps.weight", u64::MAX));
    assert!(!host_expert("blk.0.ffn_gate_shexp.weight", u64::MAX));
    assert!(!host_expert("blk.0.ffn_gate_inp.weight", u64::MAX));
}

// --- XT dynamic budgeting (7900xt branch): sparsest-first spill to fit a byte budget. ---

pub(crate) fn is_routed_exps(name: &str) -> bool {
    name.ends_with(".ffn_gate_exps.weight")
        || name.ends_with(".ffn_up_exps.weight")
        || name.ends_with(".ffn_down_exps.weight")
}

pub(crate) fn block_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse().ok()
}

fn append_to_arenas(
    indices: &[usize],
    ts: &[gguf::TensorInfo],
    heap: Heap,
    arenas: &mut Vec<(Heap, u64)>,
    cur: &mut Option<usize>,
    placements: &mut Vec<Placement>,
) {
    for &i in indices {
        let t = &ts[i];
        let bytes = t.n_bytes();
        assert!(bytes <= ARENA_MAX, "{} does not fit one arena", t.name);
        let a = match *cur {
            Some(a) if arenas[a].1.next_multiple_of(ALIGN) + bytes <= ARENA_MAX => a,
            _ => {
                arenas.push((heap, 0));
                arenas.len() - 1
            }
        };
        *cur = Some(a);
        let offset = arenas[a].1.next_multiple_of(ALIGN);
        arenas[a].1 = offset + bytes;
        placements.push(Placement {
            tensor: i,
            heap,
            arena: a,
            offset,
            bytes,
        });
    }
}

fn simulate_device_bytes(
    indices: &[usize],
    ts: &[gguf::TensorInfo],
    arenas: &[(Heap, u64)],
    cur: Option<usize>,
) -> u64 {
    let mut dev_total: u64 = arenas
        .iter()
        .enumerate()
        .filter(|&(idx, a)| a.0 == Heap::Device && Some(idx) != cur)
        .map(|(_, a)| a.1.next_multiple_of(ALIGN))
        .sum();
    let mut cur_used = cur.map(|idx| arenas[idx].1).unwrap_or(0);
    for &i in indices {
        let bytes = ts[i].n_bytes();
        let next_off = cur_used.next_multiple_of(ALIGN);
        if cur_used > 0 && next_off + bytes <= ARENA_MAX {
            cur_used = next_off + bytes;
        } else {
            if cur_used > 0 {
                dev_total += cur_used.next_multiple_of(ALIGN);
            }
            cur_used = bytes;
        }
    }
    if cur_used > 0 {
        dev_total += cur_used.next_multiple_of(ALIGN);
    }
    dev_total
}

/// Like [`plan_with`], but when `device_budget` is `Some(max_bytes)`, keeps all dense/non-expert
/// tensors in [`Heap::Device`] and overflows whole MoE layers' routed-expert tensors to
/// [`Heap::Host`] once `Heap::Device` would exceed `max_bytes` (prioritizing `blk.40` MTP first).
pub fn plan_with_budget(model: &Model, bar: bool, device_budget: Option<u64>) -> Plan {
    let ts = model.tensors();
    let mut order: Vec<usize> = (0..ts.len())
        .filter(|&i| ts[i].shard == 0 && !HOST_ONLY.contains(&ts[i].name.as_str()))
        .collect();
    order.sort_by_key(|&i| ts[i].offset);

    let mut bar_tensors = Vec::new();
    let mut dev_dense = Vec::new();
    let mut exp_groups: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut group_order: Vec<usize> = Vec::new();

    for &i in &order {
        let name = &ts[i].name;
        if bar && BAR.contains(&name.as_str()) {
            bar_tensors.push(i);
        } else if is_routed_exps(name) {
            let blk = block_index(name).unwrap_or(usize::MAX);
            if !exp_groups.contains_key(&blk) {
                group_order.push(blk);
            }
            exp_groups.entry(blk).or_default().push(i);
        } else {
            dev_dense.push(i);
        }
    }
    // Keep MTP block (blk.40) resident first; place broadest trunk layers next so the sparsest
    // layers (lowest unique expert count / highest LFU hit rate) spill to Host first.
    group_order.sort_by_key(|&b| {
        if b == 40 {
            (0usize, 0usize, b)
        } else if let Some(pos) = SPARSE_SPILL_ORDER.iter().position(|&x| x == b) {
            (2usize, SPARSE_SPILL_ORDER.len() - pos, b)
        } else {
            (1usize, 0usize, b)
        }
    });

    let mut arenas: Vec<(Heap, u64)> = Vec::new();
    let mut placements = Vec::new();

    let mut cur_dev = None;
    append_to_arenas(
        &dev_dense,
        ts,
        Heap::Device,
        &mut arenas,
        &mut cur_dev,
        &mut placements,
    );

    // XT13 A/B knob (WIP, uncommitted): MOE_SPILL_FORCE=<csv> pins these trunk blocks to Host
    // regardless of the device budget; the rest still follow the greedy fit.
    let spill_force: Vec<usize> = std::env::var("MOE_SPILL_FORCE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_default();

    let mut host_exps = Vec::new();
    for blk in group_order {
        let grp = &exp_groups[&blk];
        let fits = match device_budget {
            None => true,
            Some(max_b) => {
                !spill_force.contains(&blk)
                    && simulate_device_bytes(grp, ts, &arenas, cur_dev) <= max_b
            }
        };
        if fits {
            append_to_arenas(
                grp,
                ts,
                Heap::Device,
                &mut arenas,
                &mut cur_dev,
                &mut placements,
            );
        } else {
            host_exps.extend_from_slice(grp);
        }
    }

    let mut cur_bar = None;
    append_to_arenas(
        &bar_tensors,
        ts,
        Heap::Bar,
        &mut arenas,
        &mut cur_bar,
        &mut placements,
    );

    let mut cur_host = None;
    append_to_arenas(
        &host_exps,
        ts,
        Heap::Host,
        &mut arenas,
        &mut cur_host,
        &mut placements,
    );

    for a in &mut arenas {
        a.1 = a.1.next_multiple_of(ALIGN);
    }
    Plan { placements, arenas }
}
