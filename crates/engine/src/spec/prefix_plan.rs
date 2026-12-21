//! XT85-prefix: the pure planner for the park-refusal **prefix fallback** — no decoder or
//! shelf access, so the decision is unit-testable without a GPU, like [`super::victim_plan`].
//!
//! When a live sequence's full park is refused and the victim retry was futile (freeing cold
//! shelf data still fell short of `short`), the sequence is lost whole today: it re-prefills
//! from token 0 on return. The prefix fallback instead parks the longest *protected-checkpoint*
//! prefix that fits the free host bytes, so the session resumes from that checkpoint and
//! re-prefills only its tail — turning "lose everything" into "reprocess part". That is the
//! multi-session retention goal: two long histories sharing a tight host budget each keep their
//! head instead of one winning whole while the other is dropped.
//!
//! A prefix entry resumes exactly like a trim cut: `Shelved.seq` stays full, `Parked.len` is the
//! prefix length, so `resume` lands on a checkpoint below `seq.len()` (`back` stays unset) and
//! the tail re-prefills through the existing prefix-match path. Execution wiring (calling
//! `Decoder::park_with` at the chosen prefix from the refusal path in [`super::session`]) lands
//! with that change; this module is the decision core plus its gate. Default off — refusals
//! behave exactly as before until `MOE_PARK_PREFIX_FALLBACK=1`.

use std::sync::OnceLock;

/// XT85-prefix gate (`MOE_PARK_PREFIX_FALLBACK=1|true|on`): on a host-cache refusal where the
/// victim retry was futile, engage the prefix fallback (park the longest fitting checkpoint
/// prefix) instead of losing the live sequence whole. Default off.
static PREFIX_FALLBACK: OnceLock<bool> = OnceLock::new();

pub(super) fn prefix_park_fallback_on() -> bool {
    *PREFIX_FALLBACK.get_or_init(|| {
        matches!(
            std::env::var("MOE_PARK_PREFIX_FALLBACK").ok().as_deref(),
            Some("1") | Some("true") | Some("on")
        )
    })
}

/// The largest protected-checkpoint prefix of `full_len` that fits in `available` host bytes.
///
/// `checkpoints` are the protected (resumable) checkpoint positions — the same set a trim may
/// cut back to; order does not matter. A park of length `n` costs roughly `fixed` non-scaling
/// bytes (the end-checkpoint slot) plus `per_token * n` KV payload. Returns the largest `c` with
/// `0 < c < full_len` and `fixed + per_token*c <= available`, or None when even the smallest
/// checkpoint does not fit (loss is unavoidable) or no checkpoint is a proper prefix. The caller
/// still runs the real cap check via `park_with`, so an over-estimate here costs one refused
/// attempt, never correctness; an under-estimate parks a shorter prefix than possible (still a
/// win over total loss).
pub(super) fn prefix_park_target(
    full_len: u32,
    checkpoints: &[u32],
    per_token: u64,
    fixed: u64,
    available: u64,
) -> Option<u32> {
    let mut best = None;
    for &c in checkpoints {
        if c == 0 || c >= full_len {
            continue; // a proper prefix only — c == full_len is the refused full park
        }
        let cost = fixed.saturating_add(per_token.saturating_mul(u64::from(c)));
        if cost <= available && best.is_none_or(|b| c > b) {
            best = Some(c);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::prefix_park_target as target;

    #[test]
    fn picks_the_largest_checkpoint_that_fits() {
        let cps = [100u32, 200, 300, 400];
        assert_eq!(target(500, &cps, 1, 0, 250), Some(200));
    }

    #[test]
    fn fixed_overhead_shrinks_the_reachable_prefix() {
        let cps = [100u32, 200, 300];
        // per_token=1, fixed=150: c=300 -> 450 > 400; c=200 -> 350 <= 400.
        assert_eq!(target(500, &cps, 1, 150, 400), Some(200));
    }

    #[test]
    fn none_when_even_the_smallest_checkpoint_does_not_fit() {
        let cps = [100u32, 200];
        assert_eq!(target(500, &cps, 10, 0, 50), None);
    }

    #[test]
    fn never_returns_the_full_length() {
        // A checkpoint exactly at full_len is the refused full park, not a prefix.
        let cps = [100u32, 500];
        assert_eq!(target(500, &cps, 1, 0, 10_000), Some(100));
    }

    #[test]
    fn skips_the_zero_checkpoint() {
        let cps = [0u32, 100, 200];
        assert_eq!(target(500, &cps, 1, 0, 250), Some(200));
    }

    #[test]
    fn order_does_not_matter() {
        let cps = [300u32, 100, 200];
        assert_eq!(target(500, &cps, 1, 0, 250), Some(200));
    }

    #[test]
    fn empty_checkpoint_set_is_none() {
        assert_eq!(target(500, &[], 1, 0, 10_000), None);
    }

    #[test]
    fn saturating_cost_never_overflows_into_a_fit() {
        // per_token = u64::MAX: every cost saturates above any realistic available -> None.
        assert_eq!(target(500, &[100u32, 200], u64::MAX, 0, 1 << 40), None);
    }
}