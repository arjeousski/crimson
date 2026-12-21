// One pass of mvr_iq4_xs.comp over the workgroup's rows for H columns (H = 1 or 2, defined by the
// includer together with the function name WALK): loads the lane's activations of the H slots, walks the
// rows, joins the wave halves and writes y. No test of the hit count in here (TODO K3).
void WALK(uint e, uint s0, uint s1) {
    uint t = gl_LocalInvocationIndex, sbk = t & 63u, stream = t >> 6, wave = t >> 5;
    uint sl[2] = uint[2](s0, s1);
    vec4 xr[H][8];
    [[unroll]] for (uint c = 0u; c < H; c++)
        [[unroll]] for (uint g = 0u; g < 8u; g++) xr[c][g] = XV4(p.x + uint64_t(4u * (sl[c] / max(p.x_div, 1u)) * p.x_stride)).v[8u * sbk + g];
    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + 3u) / 4u;                     // uniform
    uint sb = sbk >> 3, ib = sbk & 7u;
#ifdef EK_TABLE
    uint64_t wa = EKAddresses(p.w).value[e] + uint64_t(136u * sb);
#else
    uint64_t wa = (p.w_stride != 0ul ? p.w + uint64_t(e) * p.w_stride : WPtrBuf(p.w).v[e]) + uint64_t(136u * sb);
#endif
    uint hsh = 16u + 2u * ib, lsh = 8u * (ib >> 1) + 4u * (ib & 1u);
    // AHEAD (TODO K11): the weights of AHEAD rows of the stream are loaded together, then the rows are
    // computed — a wave waits once per AHEAD rows, with all their loads in flight, instead of once per row
    // for the two loads of that row. A row past the workgroup's end is loaded from the matrix's last row
    // (read, not used), so that no load stands under a branch. The same sums in the same order.
    for (uint i0 = 0u; AHEAD != 0u && i0 < iters; i0 += AHEAD) {
        uint hh[4], ss[4], qq[4][4];
        [[unroll]] for (uint u = 0u; u < 4u; u++) {
            if (u < AHEAD) {
                uint rc = min(r0 + stream + 4u * (i0 + u), p.rows - 1u);
                W32 w = W32(wa + uint64_t(rc) * uint64_t(p.row_bytes));
                hh[u] = w.v[0];
                ss[u] = w.v[1];
                [[unroll]] for (uint g = 0u; g < 4u; g++) qq[u][g] = w.v[2u + 4u * ib + g];
            }
        }
        [[unroll]] for (uint u = 0u; u < 4u; u++) {
            if (u < AHEAD && i0 + u < iters) {
                uint i = i0 + u, row = r0 + stream + 4u * i;
                float a[H];
                [[unroll]] for (uint c = 0u; c < H; c++) a[c] = 0.0;
                if (row < rend) {
                    uint ls = ((ss[u] >> lsh) & 15u) | (((hh[u] >> hsh) & 3u) << 4);
                    float dl = unpackHalf2x16(hh[u]).x * float(int(ls) - 32);
                    float sm[H];
                    [[unroll]] for (uint c = 0u; c < H; c++) sm[c] = 0.0;
                    [[unroll]] for (uint g = 0u; g < 4u; g++) {
                        vec4 lo, hi;
                        [[unroll]] for (uint k = 0u; k < 4u; k++) {
                            if (LUT == 2u) {
                                vec2 v = lut2[(qq[u][g] >> (8u * k)) & 255u];
                                lo[k] = v.x;
                                hi[k] = v.y;
                            } else if (LUT == 1u) {
                                lo[k] = lut1[(qq[u][g] >> (8u * k)) & 15u];
                                hi[k] = lut1[(qq[u][g] >> (8u * k + 4u)) & 15u];
                            } else {
                                lo[k] = KV[(qq[u][g] >> (8u * k)) & 15u];
                                hi[k] = KV[(qq[u][g] >> (8u * k + 4u)) & 15u];
                            }
                        }
                        [[unroll]] for (uint c = 0u; c < H; c++) sm[c] += dot(lo, xr[c][g]) + dot(hi, xr[c][4u + g]);
                    }
                    [[unroll]] for (uint c = 0u; c < H; c++) a[c] = dl * sm[c];
                }
                [[unroll]] for (uint c = 0u; c < H; c++) {
                    float v = a[c];
                    for (uint o = 16u; o > 0u; o >>= 1u) v += subgroupShuffleXor(v, o);
                    if ((t & 31u) == 0u) pw[(c * ITER_MAX + i) * 8u + wave] = v;
                }
            }
        }
    }
    for (uint i = 0u; AHEAD == 0u && i < iters; i++) {
        uint row = r0 + stream + 4u * i;
        float a[H];
        [[unroll]] for (uint c = 0u; c < H; c++) a[c] = 0.0;
        if (row < rend) {                             // uniform per wave
            W32 w = W32(wa + uint64_t(row) * uint64_t(p.row_bytes));
            uint h = w.v[0], sl = w.v[1];
            uint q[4];
            [[unroll]] for (uint g = 0u; g < 4u; g++) q[g] = w.v[2u + 4u * ib + g];
            uint ls = ((sl >> lsh) & 15u) | (((h >> hsh) & 3u) << 4);
            float dl = unpackHalf2x16(h).x * float(int(ls) - 32);
            float sm[H];
            [[unroll]] for (uint c = 0u; c < H; c++) sm[c] = 0.0;
            [[unroll]] for (uint g = 0u; g < 4u; g++) {
                vec4 lo, hi;
                [[unroll]] for (uint k = 0u; k < 4u; k++) {
                    if (LUT == 2u) {
                        vec2 v = lut2[(q[g] >> (8u * k)) & 255u];
                        lo[k] = v.x;
                        hi[k] = v.y;
                    } else if (LUT == 1u) {
                        lo[k] = lut1[(q[g] >> (8u * k)) & 15u];
                        hi[k] = lut1[(q[g] >> (8u * k + 4u)) & 15u];
                    } else {
                        lo[k] = KV[(q[g] >> (8u * k)) & 15u];
                        hi[k] = KV[(q[g] >> (8u * k + 4u)) & 15u];
                    }
                }
                [[unroll]] for (uint c = 0u; c < H; c++) sm[c] += dot(lo, xr[c][g]) + dot(hi, xr[c][4u + g]);
            }
            [[unroll]] for (uint c = 0u; c < H; c++) a[c] = dl * sm[c];
        }
        [[unroll]] for (uint c = 0u; c < H; c++) {
            float v = a[c];
            for (uint o = 16u; o > 0u; o >>= 1u) v += subgroupShuffleXor(v, o);
            if ((t & 31u) == 0u) pw[(c * ITER_MAX + i) * 8u + wave] = v;
        }
    }
    barrier();
    // One lane per row joins its two wave sums.
    uint row = r0 + t;
    if (row < rend) {
        uint off = (t / 4u) * 8u + 2u * (t & 3u);
        [[unroll]] for (uint c = 0u; c < H; c++) {
            uint o = c * ITER_MAX * 8u + off;
            F32Buf(p.y).v[sl[c] * p.y_stride + row] = pw[o] + pw[o + 1u];
        }
    }
}
