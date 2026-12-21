//! Byte offsets for host writes and kernel arguments in the shared step buffer.

/// Step-buffer layout (bytes).
pub const STEP_PLE: u64 = 256;
/// XT74: round tick (u32 word 8) incremented once per step/window call; the
/// `moe_check` kernel reads it for lazy freq decay (age = tick − last_touch).
pub const STEP_TICK: u64 = 32;
/// XT72 v3: moe_cache tick mirror (u32 word 9), advanced once per step/window call
/// under `MOE_DEVICE_CHECK=1`; the `moe_check` kernel stamps `dev_last_used` with it.
pub const STEP_MC_TICK: u64 = 36;
pub const STEP_PARAMS: u64 = STEP_PLE + 2048 * 4;
pub const STEP_OUT: u64 = STEP_PARAMS + 512;
pub const STEP_BYTES: u64 = 128 << 10;
/// Verify window (TODO 6.3): word 0 = position of column 0, word 2 = columns of the previous window to
/// commit, words 4.. = the columns' token ids; per column a gathered PLE embedding (f32[2048]), a
/// [`crate::sample::SampleParams`] and a [`crate::sample::SampleOut`].
pub const STEP_WIN_TOK: u64 = 16;
pub const STEP_WIN_PLE: u64 = 65536;
pub const STEP_WIN_PARAMS: u64 = STEP_WIN_PLE + 4 * 2048 * 4;
pub const STEP_WIN_PARAMS_STRIDE: u64 = 512;
pub const STEP_WIN_OUT: u64 = STEP_WIN_PARAMS + 4 * STEP_WIN_PARAMS_STRIDE;
pub const STEP_WIN_OUT_STRIDE: u64 = 1024;
/// Most columns of a verify window.
pub const MAX_COLS: usize = 4;
/// MTP draft path (TODO 6.1): per MTP step slot i, its position at `STEP_MTP_POS + 16 i` (u32);
/// the input token of slot i at `STEP_MTP_TOK + 4 i`; greedy sampler parameters; one `SampleOut`
/// per draft; a host-written hidden row for debugging (f32[8192]).
pub const STEP_MTP_POS: u64 = 9728;
pub const STEP_MTP_TOK: u64 = 9984;
pub const STEP_MTP_PARAMS: u64 = 10240;
pub const STEP_MTP_OUT: u64 = 10752;
pub const STEP_MTP_OUT_STRIDE: u64 = 1024;
pub const STEP_MTP_H: u64 = 16384;
/// Most draft steps per round.
pub const MAX_DRAFT: usize = 4;
