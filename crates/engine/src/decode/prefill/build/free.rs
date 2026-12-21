//! Release and size of the prefill scratch.

use super::*;

impl Prefill {
    pub(in crate::decode) fn destroy(self, gpu: &Gpu) {
        self.gemm.destroy(gpu);
        if let Some(xtx) = self.xtx {
            gpu.destroy_kernel(xtx.conv);
            gpu.destroy_kernel(xtx.norm);
        }
        #[cfg(feature = "kernel-tuning")]
        for k in self.delta_prep.into_iter().flatten() {
            gpu.destroy_kernel(k);
        }
        for k in [
            self.pre,
            self.mid,
            self.post,
            self.comb,
            self.conv,
            self.delta.0,
            self.gdn_prep,
            self.gdn_scan,
            self.ple_mix,
            self.ple_conv,
            self.sort,
            self.gather,
            self.attn_q8,
        ]
        .into_iter()
        .chain(self.attn_q8_ring)
        .chain(self.stage_k)
        .chain(self.pair.into_iter().flat_map(pair::Pair::kernels))
        {
            gpu.destroy_kernel(k);
        }
        if let Some((k, _)) = self.exp_gu {
            gpu.destroy_kernel(k);
        }
        if let Some((k, _)) = self.upmix {
            gpu.destroy_kernel(k);
        }
        for k in self.batch.into_iter().flat_map(batch::Kernels::each) {
            gpu.destroy_kernel(k);
        }
        if let Some(k) = self.mtp_in_batch {
            gpu.destroy_kernel(k);
        }
        for (_, k) in self.exp.into_iter().chain(self.exp1) {
            gpu.destroy_kernel(k);
        }
        if let Some(e) = self.exp_int {
            for k in [e.q4_k, e.subsum, e.iq4_xs, e.dq5]
                .into_iter()
                .chain(e.mul5)
            {
                gpu.destroy_kernel(k);
            }
        }
        if let Some(i) = self.img {
            i.destroy(gpu);
        }
        if !self.arena_alias {
            gpu.free(self.buf);
        }
        gpu.free(self.pstep);
        gpu.free(self.ple_emb);
    }

    /// Bytes of device memory the prefill scratch takes: (scratch, step + PLE rows in the BAR).
    pub(in crate::decode) fn bytes(&self) -> (u64, u64) {
        (self.buf.size, self.pstep.size + self.ple_emb.size)
    }
}
