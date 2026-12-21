// One pass of mvr_q4_k.comp over the workgroup's rows for H columns (H = 1 or 2, defined by the includer
// together with the function name WALK): loads the lane's activations of the H slots and their sums,
// walks the rows and writes y. No test of the hit count in here (TODO K3).
void WALK(uint e, uint s0, uint s1) {
    uint t = gl_LocalInvocationIndex, j16 = t & 15u, stream = t >> 4;
    uint sl[2] = uint[2](s0, s1);
    vec4 xr[H][8];
    float xs[H];
    [[unroll]] for (uint c = 0u; c < H; c++) {
        precise float s = 0.0;
        [[unroll]] for (uint g = 0u; g < 8u; g++) {
            xr[c][g] = XV4(p.x + uint64_t(4u * (sl[c] / max(p.x_div, 1u)) * p.x_stride)).v[8u * j16 + g];
            s += dot(vec4(1.0), xr[c][g]);
        }
        xs[c] = s;
    }
#ifdef Q4_I8
    // Experiment (TODO K9): the lane's 32 activations as int8 with one scale (max |x| / 127), four per
    // word; the row loop then takes one integer dot per word. A number-format change (H = 1 only).
    vec4 am = vec4(0.0);
    [[unroll]] for (uint g = 0u; g < 8u; g++) am = max(am, abs(xr[0][g]));
    float amax = max(max(am.x, am.y), max(am.z, am.w));
    float sx = amax / 127.0, inv = amax > 0.0 ? 127.0 / amax : 0.0;
    int xi[8];
    [[unroll]] for (uint g = 0u; g < 8u; g++) {
        ivec4 r = ivec4(roundEven(xr[0][g] * inv)) & 255;
        xi[g] = r.x | (r.y << 8) | (r.z << 16) | (r.w << 24);
    }
#endif
    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + 15u) / 16u;                   // uniform
    uint sb = j16 >> 3, j = j16 & 7u, P = j >> 1, sh = 4u * (j & 1u);
#ifdef EK_TABLE
    uint64_t wa = EKAddresses(p.w).value[e] + uint64_t(144u * sb);
#else
    uint64_t wa = (p.w_stride != 0ul ? p.w + uint64_t(e) * p.w_stride : WPtrBuf(p.w).v[e]) + uint64_t(144u * sb);
#endif
#ifndef Q4_I8
    // AHEAD (TODO K11): the weights of AHEAD rows of the stream are loaded together, then the rows are
    // computed (see inc/mvr_iq4_xs_walk.glsl). The same sums in the same order.
    for (uint i0 = 0u; AHEAD != 0u && i0 < iters; i0 += AHEAD) {
        uvec4 hh[4], qa[4], qb[4];
        [[unroll]] for (uint u = 0u; u < 4u; u++) {
            if (u < AHEAD) {
                uint rc = min(r0 + stream + 16u * (i0 + u), p.rows - 1u);
                W128 w = W128(wa + uint64_t(rc) * uint64_t(p.row_bytes));
                hh[u] = w.v[0];
                qa[u] = w.v[1u + 2u * P];
                qb[u] = w.v[2u + 2u * P];
            }
        }
        [[unroll]] for (uint u = 0u; u < 4u; u++) {
            if (u < AHEAD && i0 + u < iters) {
                uint row = r0 + stream + 16u * (i0 + u);
                precise float a[H];
                [[unroll]] for (uint c = 0u; c < H; c++) a[c] = 0.0;
                if (row < rend) {
                    uvec4 h = hh[u], q0 = qa[u], q1 = qb[u];
                    vec2 dm = unpackHalf2x16(h.x);
                    uvec2 sm = scale_min_k4(j, uint[3](h.y, h.z, h.w));
                    uint qd[8] = uint[8](q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w);
                    precise float s[H];
                    [[unroll]] for (uint c = 0u; c < H; c++) s[c] = 0.0;
                    [[unroll]] for (uint g = 0u; g < 8u; g++) {
                        uint q = qd[g] >> sh;
                        vec4 wv;
                        if (Q4B != 0u) {
                            uint m = q & 0x0F0F0F0Fu;
                            wv = vec4(m & 255u, (m >> 8) & 255u, (m >> 16) & 255u, m >> 24);
                        } else {
                            wv = vec4(q & 15u, (q >> 8) & 15u, (q >> 16) & 15u, (q >> 24) & 15u);
                        }
                        [[unroll]] for (uint c = 0u; c < H; c++) s[c] += dot(wv, xr[c][g]);
                    }
                    [[unroll]] for (uint c = 0u; c < H; c++)
                        a[c] = dm.x * float(sm.x) * s[c] - dm.y * float(sm.y) * xs[c];
                }
                [[unroll]] for (uint c = 0u; c < H; c++) {
                    float v = a[c];
                    for (uint o = 8u; o > 0u; o >>= 1u) v += subgroupShuffleXor(v, o);
                    if (j16 == 0u && row < rend) F32Buf(p.y).v[sl[c] * p.y_stride + row] = v;
                }
            }
        }
    }
#endif
    for (uint i = 0u; AHEAD == 0u && i < iters; i++) {
        uint row = r0 + stream + 16u * i;
        precise float a[H];
        [[unroll]] for (uint c = 0u; c < H; c++) a[c] = 0.0;
        if (row < rend) {                             // uniform per half-wave
            W128 w = W128(wa + uint64_t(row) * uint64_t(p.row_bytes));
            uvec4 h = w.v[0], q0 = w.v[1u + 2u * P], q1 = w.v[2u + 2u * P];
            vec2 dm = unpackHalf2x16(h.x);
            uvec2 sm = scale_min_k4(j, uint[3](h.y, h.z, h.w));
            uint qd[8] = uint[8](q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w);
            precise float s[H];
            [[unroll]] for (uint c = 0u; c < H; c++) s[c] = 0.0;
#ifdef Q4_I8
            int is = 0;
            [[unroll]] for (uint g = 0u; g < 8u; g++)
                is += dotPacked4x8EXT((qd[g] >> sh) & 0x0F0F0F0Fu, xi[g]);
            s[0] = sx * float(is);
#else
            [[unroll]] for (uint g = 0u; g < 8u; g++) {
                uint q = qd[g] >> sh;
                vec4 wv;
                if (Q4B != 0u) {                      // mask once, then one byte conversion per weight
                    uint m = q & 0x0F0F0F0Fu;
                    wv = vec4(m & 255u, (m >> 8) & 255u, (m >> 16) & 255u, m >> 24);
                } else {
                    wv = vec4(q & 15u, (q >> 8) & 15u, (q >> 16) & 15u, (q >> 24) & 15u);
                }
                [[unroll]] for (uint c = 0u; c < H; c++) s[c] += dot(wv, xr[c][g]);
            }
#endif
            [[unroll]] for (uint c = 0u; c < H; c++)
                a[c] = dm.x * float(sm.x) * s[c] - dm.y * float(sm.y) * xs[c];
        }
        [[unroll]] for (uint c = 0u; c < H; c++) {
            float v = a[c];
            for (uint o = 8u; o > 0u; o >>= 1u) v += subgroupShuffleXor(v, o);
            if (j16 == 0u && row < rend) F32Buf(p.y).v[sl[c] * p.y_stride + row] = v;
        }
    }
}
