//! Parking decisions, recorded in the order they affect the shared shelf.

use super::*;

/// A decision about the outgoing sequence, without any prompt contents.
#[derive(Clone, Debug, Default)]
pub struct ParkAttempt {
    pub outcome: ParkOutcome,
    pub reason: &'static str,
    pub tokens: usize,
    /// Would this length use the tiered host planes?
    pub handed: bool,
    /// Logical charge including the end checkpoint, before thinning.
    pub requested_bytes: u64,
    pub kv_bytes: u64,
    pub checkpoint_bytes: u64,
    pub slots_used: usize,
    pub slot_limit: usize,
    /// Incoming KV plus indispensable checkpoints and IDs, plus any retained source.
    pub minimum_bytes: u64,
    /// For host refusals these two values come from the failing allocation check.
    pub failed_need_bytes: Option<u64>,
    pub failed_free_bytes: Option<u64>,
    pub host_before_bytes: u64,
    pub host_after_bytes: u64,
    pub host_peak_bytes: u64,
    pub reserve_bytes: u64,
    pub before_bytes: u64,
    pub budget_bytes: u64,
    /// Did this attempt evict or thin a previously parked sequence?
    pub changed_existing: bool,
    pub thinned: usize,
}

impl ParkAttempt {
    pub(super) fn after_allocation(&mut self, dec: &Decoder, result: &Result<Parked>) {
        let mem = dec.host_cache_memory();
        self.host_after_bytes = mem.total_bytes;
        self.host_peak_bytes = mem.park_peak_bytes;
        if let Err(gpu::Error::OutOfBudget { need, free, .. }) = result {
            self.failed_need_bytes = Some(*need);
            self.failed_free_bytes = Some(*free);
        }
    }

    pub(super) fn record(
        mut self,
        st: &mut Stats,
        outcome: ParkOutcome,
        reason: &'static str,
    ) -> ParkOutcome {
        self.outcome = outcome;
        self.reason = reason;
        st.parked |= outcome == ParkOutcome::Parked;
        st.park_refused |= outcome == ParkOutcome::Refused;
        st.cache_events.push(CacheEvent::Park(self));
        outcome
    }
}

/// A request can cause several events, including a park followed by a restore.
#[derive(Clone, Debug)]
pub enum CacheEvent {
    Park(ParkAttempt),
    Evict {
        tokens: usize,
        handed: bool,
        reason: &'static str,
    },
    Restore {
        tokens: usize,
        handed: bool,
        reused: usize,
        /// A prefix copy leaves the original sequence available for another request.
        retained: bool,
        /// The incoming prompt diverged before the original prompt ended.
        branch: bool,
    },
}

impl Stats {
    /// Combine checkpoint and cache work in execution order. The first run's
    /// prefix, resume point and token counts still describe the user's prompt.
    pub fn append_cache(&mut self, next: &mut Self) {
        self.pair_rounds += next.pair_rounds;
        self.prefill_wait_s += next.prefill_wait_s;
        self.ckpts += next.ckpts;
        self.ckpt_s += next.ckpt_s;
        self.parked |= next.parked;
        self.park_refused |= next.park_refused;
        self.unparked |= next.unparked;
        self.swap_s += next.swap_s;
        self.evicted += next.evicted;
        self.trimmed += next.trimmed;
        self.thinned += next.thinned;
        self.forked |= next.forked;
        self.switched |= next.switched;
        self.switch_s += next.switch_s;
        self.cache_events.append(&mut next.cache_events);
    }
}

/// The decoder-wide snapshot after a request. The shelf charge additionally
/// includes token IDs, which are CPU vectors outside the Vulkan buffer cap.
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheMemory {
    pub buffers: crate::decode::HostCacheMemory,
    pub parked_payload_bytes: u64,
    pub parked_plane_bytes: u64,
    pub parked_token_bytes: u64,
}

impl Session {
    pub fn cache_memory(&self, dec: &Decoder) -> CacheMemory {
        let parked_payload_bytes = self.shelf.iter().map(|s| s.p.bytes()).sum();
        CacheMemory {
            buffers: dec.host_cache_memory(),
            parked_payload_bytes,
            parked_plane_bytes: self.parked_host_bytes(),
            parked_token_bytes: self.parked_bytes() - parked_payload_bytes,
        }
    }
}
