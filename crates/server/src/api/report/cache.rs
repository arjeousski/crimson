use super::*;

pub(super) fn cache_event(e: &engine::spec::CacheEvent) -> Value {
    use engine::spec::{CacheEvent, ParkOutcome};
    match e {
        CacheEvent::Park(p) => {
            let result = match p.outcome {
                ParkOutcome::Skipped => "skipped",
                ParkOutcome::Refused => "refused",
                ParkOutcome::Parked => "parked",
            };
            json!({
                "kind": "park", "result": result, "reason": p.reason,
                "tokens": p.tokens, "handed": p.handed, "requested_bytes": p.requested_bytes,
                "before_bytes": p.before_bytes, "budget_bytes": p.budget_bytes,
                "kv_bytes": p.kv_bytes, "checkpoint_bytes": p.checkpoint_bytes, "token_bytes": 4 * p.tokens,
                "minimum_bytes": p.minimum_bytes, "slots_used": p.slots_used, "slot_limit": p.slot_limit,
                "failed_need_bytes": p.failed_need_bytes, "failed_free_bytes": p.failed_free_bytes,
                "host_before_bytes": p.host_before_bytes, "host_peak_bytes": p.host_peak_bytes,
                "host_after_bytes": p.host_after_bytes, "reserve_bytes": p.reserve_bytes,
                "changed_existing": p.changed_existing, "thinned_n": p.thinned,
            })
        }
        CacheEvent::Evict {
            tokens,
            handed,
            reason,
        } => json!({
            "kind": "evict", "tokens": tokens, "handed": handed, "reason": reason,
        }),
        CacheEvent::Restore {
            tokens,
            handed,
            reused,
            retained,
            branch,
        } => json!({
            "kind": "restore", "tokens": tokens, "handed": handed, "reused": reused,
            "retained": retained, "branch": branch,
        }),
    }
}

pub(super) fn cache_memory(m: engine::spec::CacheMemory) -> Value {
    let b = m.buffers;
    json!({
        "budget_bytes": b.budget_bytes, "total_bytes": b.total_bytes, "peak_bytes": b.peak_bytes,
        "resident_kv_bytes": b.resident_kv_bytes, "spare_kv_bytes": b.spare_kv_bytes,
        "active_checkpoint_bytes": b.active_checkpoint_bytes,
        "free_checkpoint_bytes": b.free_checkpoint_bytes,
        "parked_payload_bytes": m.parked_payload_bytes, "parked_plane_bytes": m.parked_plane_bytes,
        "parked_token_bytes": m.parked_token_bytes,
        "shelf_bytes": m.parked_payload_bytes + m.parked_token_bytes,
        "reclaimed_bytes": b.reclaimed_bytes, "refusals": b.refusals,
        // XT82 page-store counters (fork): dedup hits, park copies, resident-prefix
        // skips and shared traversals, reported alongside the upstream fields.
        "page_hits": b.page_hits, "page_copies": b.page_copies, "page_skips": b.page_skips,
        "page_branch_skips": b.page_branch_skips,
        "page_shared_traversals": b.page_shared_traversals,
    })
}
