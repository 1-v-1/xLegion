// qsa_attn.cu, the GB10 (compute capability 12.x) prompt kernel: attn_mma_kernel's arithmetic
// with two CTAs per SM (attn_gb_kernel, #828). Ampere (8.0-8.7) takes it too (#1212): sm_86 has
// the GB10's 100 KB per SM, the A100 164 KB (still one attn_mma_kernel CTA per SM at HD 256).
// So does Ada (8.9, 100 KB per SM; #1213 round 30).
//
// Not a standalone header: qsa_attn.cu includes it inside its anonymous namespace, after
// sm80/qsa_attn.cuh (MCH, mma16816, cp_async16, ...). The ldmatrix wrappers keep the
// __CUDA_ARCH__ guards and __trap() stubs, so the file compiles for every target architecture;
// use_gb<HD>() in qsa_attn.cu picks this kernel per device at run time.
//
// attn_mma_kernel needs ~87 KB of shared memory at HD 256 (q hi + lo, and two stages of K and
// V), so the GB10 (100 KB per SM) runs one CTA of 4 warps per SM: one warp per scheduler, each
// stalling on its own shared-memory loads, MMA chains and barriers (the mma.sync pipe ran at
// about a third of its rate on a 32K prompt). This kernel computes every value the same way,
// in the same order (the bits are attn_mma_kernel's), from ~39 KB, two CTAs per SM:
// - q's hi and lo fragments live in registers for the whole CTA (built once from global
//   memory), instead of shared memory reloaded for every chunk;
// - one K and one V buffer, filled out of phase: K of the next chunk is copied while the
//   softmax and p.v of this one run, V of the next while its scores run;
// - fragments come from ldmatrix (K, and V transposed), and the softmax writes p's hi and lo
//   halves once, where every warp used to convert the whole chunk's p for itself.

template <int HD>
struct GbSmem {
    static constexpr int R = HD + 8;    // halves per K / V row (conflict-free ldmatrix rows)
    static constexpr int PR = MCH + 8;  // halves per p row
    __half k[MCH][R];
    __half v[MCH][R];
    __half ph[ROWS][PR];
    __half pl[ROWS][PR];
    float s[ROWS][MCH + 4];
    float qmax[THREADS / 32];
    float alpha[ROWS];
    float lsum[ROWS];
    float mrow[ROWS];
};

__device__ __forceinline__ void ldmatrix_x4(uint32_t * r, const void * smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#else
    __trap();
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t * r, const void * smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#else
    __trap();
#endif
}

template <int HD>
__global__ void __launch_bounds__(THREADS, 2) attn_gb_kernel(legion_qsa_attn p) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    GbSmem<HD> & S = *reinterpret_cast<GbSmem<HD> *>(smem_raw);
    constexpr int PIECES = HD * 2 / 16;              // 16-byte pieces per K or V row
    constexpr int ROWS_PER_PASS = THREADS / PIECES;  // rows a pass of the CTA copies
    constexpr int RPT = MCH / ROWS_PER_PASS;         // rows each thread copies
    constexpr int DW = HD / 4;                       // p.v dims per warp
    constexpr int NT = DW / 8;                       // p.v n-tiles per warp
    constexpr int KS = HD / 16;                      // score K steps
    static_assert(THREADS % PIECES == 0 && MCH % ROWS_PER_PASS == 0, "copy layout");
    static_assert(NT % 2 == 0 && KS % 2 == 0, "ldmatrix x4 pairs");
    const int tok = blockIdx.x, kvh = blockIdx.y;
    const int G = p.n_head / p.n_head_kv;
    const int s = tok / p.n_tok, ti = tok % p.n_tok;
    const char * qb = (const char *) p.q + (size_t) s * p.q_nb3 + (size_t) ti * p.q_nb2 +
                      (size_t) kvh * G * p.q_nb1;
    float * out = p.dst + ((size_t) tok * p.n_head + (size_t) kvh * G) * HD;
    const int32_t * sel = p.sel + (size_t) tok * p.sel_row;
    const int n = sel[0];
    const int32_t * ids = sel + 1;
    const int32_t * table = p.table + (size_t) s * p.table_width;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int pc = t % PIECES;

    // The cells of chunk c0's rows this thread copies (-1 past the selection), found once for
    // its K and its V copy.
    int cells[RPT];
    auto locate = [&](int c0) {
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
            const int c = t / PIECES + i * ROWS_PER_PASS;
            int cell = -1;
            if (c0 + c < n) {
                const int pos = __ldg(ids + c0 + c);
                cell = __ldg(table + pos / BLK) * BLK + pos % BLK;
            }
            cells[i] = cell;
        }
    };
    // One buffer's rows (K or V) of the located chunk; cells past the selection are zeros.
    auto issue = [&](const half * src, __half (*dst)[GbSmem<HD>::R]) {
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
            const int c = t / PIECES + i * ROWS_PER_PASS;
            const bool valid = cells[i] >= 0;
            const long long r = valid ? (long long) cells[i] * p.kv_row + (long long) kvh * HD : 0;
            cp_async16(&dst[c][pc * 8], reinterpret_cast<const uint4 *>(src + r) + pc, valid);
        }
        cp_async_commit();
    };
    if (n > 0) {
        locate(0);
        issue(p.k, S.k);
        issue(p.v, S.v);
    }

    // q: as attn_mma_kernel (G heads + zero rows, times a power of two that puts its largest
    // value near 2^14, split into hi + lo), straight into this thread's A fragments.
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) {
        qm = fmaxf(qm, fabsf(*(const float *) (qb + (size_t) (i / HD) * p.q_nb1 + (i % HD) * 4)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    }
    if (lane == 0) {
        S.qmax[warp] = qm;
    }
    if (t < ROWS) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) {
        frexpf(qm, &qe);  // qm < 2^qe
    }
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(p.scale_log2, qe - 14);
    uint32_t qh[KS][4], ql[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = gid + 8 * (i & 1), d = ks * 16 + 2 * tig + 8 * (i >> 1);
            const float * qr = (const float *) (qb + (size_t) h * p.q_nb1) + d;
            const float x0 = h < G ? qr[0] * qup : 0.0f;
            const float x1 = h < G ? qr[1] * qup : 0.0f;
            const __half h0 = __float2half_rn(x0), h1 = __float2half_rn(x1);
            const __half2 hi = __halves2half2(h0, h1);
            const __half2 lo = __halves2half2(__float2half_rn(x0 - __half2float(h0)),
                                              __float2half_rn(x1 - __half2float(h1)));
            qh[ks][i] = *reinterpret_cast<const uint32_t *>(&hi);
            ql[ks][i] = *reinterpret_cast<const uint32_t *>(&lo);
        }
    }

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    }

    // K of the first chunk (V may still be on its way).
    cp_async_wait<1>();
    __syncthreads();
    for (int c0 = 0; c0 < n; c0 += MCH) {
        const int nh = min(MCH, n - c0);
        const bool more = c0 + MCH < n;
        // scores: warp w = cells 8w..8w+7, every dim (K resident)
        {
            const int cb = warp * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < KS; ks += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &S.k[cb + (lane & 7)][ks * 16 + 8 * (lane >> 3)]);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float tg[4] = {0.f, 0.f, 0.f, 0.f};
                    mma16816(tg, qh[ks + h], b + 2 * h);
                    mma16816(tg, ql[ks + h], b + 2 * h);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sc[i] += tg[i];
                    }
                }
            }
            const int c = cb + 2 * tig;
            S.s[gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();
        // K is free: the next chunk's K comes in during the softmax and p.v.
        if (more) {
            locate(c0 + MCH);
            issue(p.k, S.k);
        }
        // online softmax (base 2): row t / 8, MCH / 8 cells per thread; p (at most 1) times
        // 2^14 so its lo half stays normal, split into hi + lo halves for p.v
        {
            constexpr int PER = MCH / 8;
            constexpr float VUP = 16384.0f;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                x[j] = S.s[r][sub * PER + j];
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                sum += e;
                const float pu = e * VUP;
                const __half hi = __float2half_rn(pu);
                S.ph[r][sub * PER + j] = hi;
                S.pl[r][sub * PER + j] = __float2half_rn(pu - __half2float(hi));
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        // V of this chunk (the next chunk's K may stay in flight).
        if (more) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        // p.v: warp w = dims [w HD / 4, (w + 1) HD / 4), the chunk's two K steps (hi then lo)
        // chained from a zero fragment, as attn_mma_kernel
        {
            constexpr float VDOWN = 1.0f / 16384.0f;
            float tmp[NT][4];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
            }
            const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lc = 8 * (lane >> 4);
#pragma unroll
            for (int k0 = 0; k0 < MCH; k0 += 16) {
                uint32_t ah[4], al[4];
                ldmatrix_x4(ah, &S.ph[lr][k0 + lc]);
                ldmatrix_x4(al, &S.pl[lr][k0 + lc]);
#pragma unroll
                for (int j = 0; j < NT; j += 2) {
                    uint32_t b[4];
                    ldmatrix_x4_trans(b, &S.v[k0 + lr][warp * DW + j * 8 + lc]);
                    mma16816(tmp[j], ah, b);
                    mma16816(tmp[j], al, b);
                    mma16816(tmp[j + 1], ah, b + 2);
                    mma16816(tmp[j + 1], al, b + 2);
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * VDOWN);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * VDOWN);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * VDOWN);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * VDOWN);
            }
        }
        // The next chunk's K resident, every warp done with V, p and alpha: the next V comes
        // in during the next scores.
        cp_async_wait<0>();
        __syncthreads();
        if (more) {
            issue(p.v, S.v);
        }
    }
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int d = warp * DW + j * 8 + 2 * tig;
        if (gid < G) {
            *reinterpret_cast<float2 *>(out + (size_t) gid * HD + d) =
                make_float2(acc[j][0] * i0, acc[j][1] * i0);
        }
        if (gid + 8 < G) {
            *reinterpret_cast<float2 *>(out + (size_t) (gid + 8) * HD + d) =
                make_float2(acc[j][2] * i1, acc[j][3] * i1);
        }
    }
}

// attn_gw_kernel (#1183): attn_gb_kernel's arithmetic (so attn_mma_kernel's bits) with
// warp-local copies. Every K row a warp's scores read and every V dim its p.v reads, the warp
// copies itself, so it needs no CTA barrier to refill them:
// - warp w copies K rows 8w..8w+7 (a full row per instruction) and the next chunk's right
//   after its own scores; V dims [w HD / 4, (w + 1) HD / 4) of every row, the next chunk's
//   right after its own p.v. Two CTA barriers per chunk instead of three (the scores before
//   the softmax, p and alpha before p.v);
// - the next chunk's cells come from one lane per row, their table loads issued before the
//   scores (the positions one chunk earlier still), where attn_gb_kernel's sat on the path
//   between two barriers; lanes take the rows they copy by shuffles;
// - warps whose 8 cells are all past the selection skip their score products (the cells are
//   -inf either way);
// - the copies go through L1 (cp.async.ca, #1176 round 42; see GW_CA below).

// A 32-bit load from global memory issued where it stands (not moved to its first use).
__device__ __forceinline__ int ld_issue(const int32_t * a) {
    int v;
    asm volatile("ld.global.nc.s32 %0, [%1];\n" : "=r"(v) : "l"(a));
    return v;
}

// attn_gw_kernel's variants (#1176 round 42). Every one computes every value in the same order,
// so they all give the same bits. The launcher runs GW_CA (K and V copied through L1: on a GB10
// 0.70-0.76x the time of cp.async.cg's L2-only copies on local and real prompt selections, a
// faster path even with one CTA per SM, and more so with two CTAs sharing lines);
// LEGION_DEBUG_QSA_GW_L1=0 runs 0, the kernel before. The others are probes for
// `legion qsa-bench` (PromptKernel 4-10).
constexpr int GW_CAK = 1;  // cp.async.ca: K rows through L1 (allocating)
constexpr int GW_CAV = 2;  // cp.async.ca: V rows through L1
constexpr int GW_CA = GW_CAK | GW_CAV;
constexpr int GW_FAR = 4;  // consecutive CTAs take tokens far apart (no neighbour shares a wave)
constexpr int GW_ONE = 8;  // launched with 64 KB of shared memory: one CTA per SM

// The token CTA blockIdx.x takes.
template <int VAR>
__device__ __forceinline__ int gw_token() {
    const int b = blockIdx.x, n = gridDim.x;
    if constexpr ((VAR & GW_FAR) != 0) {
        // b * m mod n, m odd, near n / golden ratio and coprime to n: a bijection.
        int m = (int) ((float) n * 0.618034f) | 1;
        for (;;) {
            int a = m, c = n;
            while (c != 0) {
                const int r = a % c;
                a = c;
                c = r;
            }
            if (a == 1) {
                break;
            }
            m += 2;
        }
        return (int) ((long long) b * m % n);
    } else {
        return b;
    }
}

__device__ __forceinline__ void cp_async16_l1(void * smem, const void * gmem, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem),
                 "r"(valid ? 16 : 0));
#else
    __trap();
#endif
}

// CODES (--dense-fp8-prompt, #1183): the output gated and quantized to the attn_output GEMM's
// FP8 codes in the epilogue (legion_qsa_attn's gate / codes / scales / sync), with the bits of
// the output written, gated by fp8_act.cu's gate kind and quantized there: each value is
// fp8_gated(gate, o) with o the value written otherwise, a token's amax the max of its CTAs'
// (an atomicMax of the bits of non-negative floats: exact in any order), and the scale and the
// codes fp8_act_row.cuh's expressions. The CTA of a token that arrives last (its ticket) writes
// the token's codes: its own values from registers, the other kv heads' from `dst`, where
// their CTAs write them after their ticket and then count themselves done. The last CTA waits
// only for CTAs that took a ticket before it, so are running: no deadlock in any launch order.
// The launch order is the plain kernel's (all tokens of kv head 0, then kv head 1, ...): a
// token-major order (#1183 round 2, clusters of a token's kv heads) cost 15% more in the main
// loop, its K/V reads sharing less of L2. The gate rows and the other heads' rows come into L2
// a few chunks before the epilogue reads them.
//
// QN (#1183, with or without CODES): q is the query before its head norm and RoPE
// (legion_qsa_attn's qn_*), and the CTA makes each of its heads' values as ggml-cuda makes
// them in the nodes node_fuse turned off: rms_norm_f32<256, true> (a row's squares summed per
// 32 columns by a warp's butterfly, the 8 sums by a second butterfly with ggml's zero lanes
// dropped: x + 0 is x; mean = sum / ncols, rsqrtf(mean + eps), scale * x * w) and rope_multi
// (qn_rope_cs and qn_column: the pair (i, i + n_dims / 2) rotated by the cos and sin of the
// position of i's section, the columns past n_dims as the norm left them). The tables live in
// S.s and the values, made once each into a q tile, in S.v until the first chunk (whose V is
// issued after the fragments are built: still before its scores). Without CODES the output is
// written as the plain kernel writes it (the gated prompt attention's codes are
// --dense-fp8-prompt's).

// warp_reduce_sum's butterfly over `width` lanes (offsets width / 2 down to 1).
template <int WIDTH>
__device__ __forceinline__ float qn_butterfly(float x) {
#pragma unroll
    for (int o = WIDTH / 2; o > 0; o >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    }
    return x;
}

// rope_multi's cos and sin of pair i (thread i0 = 2 i) of token `tok` (attn_factor applied),
// as rope.cu computes them: theta_base / freq_factor (1), then rope_yarn with ext_factor 0.
__device__ __forceinline__ void qn_rope_cs(const legion_qsa_attn & p, int tok, int i, float & c,
                                           float & s) {
    const int iw = 2 * i;
    const int * sections = p.qn_sections;
    const int32_t * pos = p.qn_pos + tok;
    const int ne02 = p.qn_pos_n;
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w = sections[1] + sections[0];
    const int sector = (iw / 2) % sect_dims;
    float theta_base = 0.0;
    if (p.qn_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections[1]) {
            theta_base = pos[ne02 * 1] * powf(p.qn_theta_scale, iw / 2.0f);
        } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
            theta_base = pos[ne02 * 2] * powf(p.qn_theta_scale, iw / 2.0f);
        } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
            theta_base = pos[0] * powf(p.qn_theta_scale, iw / 2.0f);
        } else {
            theta_base = pos[ne02 * 3] * powf(p.qn_theta_scale, iw / 2.0f);
        }
    } else {
        if (sector < sections[0]) {
            theta_base = pos[0] * powf(p.qn_theta_scale, iw / 2.0f);
        } else if (sector >= sections[0] && sector < sec_w) {
            theta_base = pos[ne02 * 1] * powf(p.qn_theta_scale, iw / 2.0f);
        } else if (sector >= sec_w && sector < sec_w + sections[2]) {
            theta_base = pos[ne02 * 2] * powf(p.qn_theta_scale, iw / 2.0f);
        } else if (sector >= sec_w + sections[2]) {
            theta_base = pos[ne02 * 3] * powf(p.qn_theta_scale, iw / 2.0f);
        }
    }
    const float freq_factor = 1.0f;
    const float theta_extrap = theta_base / freq_factor;
    const float theta = p.qn_freq_scale * theta_extrap;
    c = cosf(theta) * p.qn_attn_factor;
    s = sinf(theta) * p.qn_attn_factor;
}

// Column d of every head (x: the raw values, in place; heads at or past g untouched) after the
// norm (scales sc, weight w) and the RoPE (cos / sin of pair i at cs[i] / cs[HD / 2 + i]; the
// pair's other raw column read from the tile qt, rows of QT floats), qm their largest |value|.
// rope_multi's pair (i, i + n_dims / 2): x0 = norm(i), x1 = norm(i + n_dims / 2), column i is
// x0 cos - x1 sin and column i + n_dims / 2 is x0 sin + x1 cos; past n_dims, the norm's value.
template <int HD, int ROWS_, int QT>
__device__ __forceinline__ void qn_column(float (&x)[ROWS_], int g, const float * w,
                                          const float * sc, const float * cs, const float * qt,
                                          int n_dims, int d, float & qm) {
    const int half = n_dims / 2;
    const bool rot = d < n_dims, lo = d < half;
    const int dp = lo ? d + half : d - half;  // the pair's other column (rot)
    const int i = lo ? d : dp;
    const float wd = w[d];
    const float wp = rot ? w[dp] : 0.0f;
    const float cos_theta = rot ? cs[i] : 0.0f;
    const float sin_theta = rot ? cs[HD / 2 + i] : 0.0f;
#pragma unroll
    for (int h = 0; h < ROWS_; ++h) {
        if (h < g) {
            float v;
            if (!rot) {
                v = sc[h] * x[h] * wd;
            } else if (lo) {
                const float x0 = sc[h] * x[h] * wd;
                const float x1 = sc[h] * qt[h * QT + dp] * wp;
                v = x0 * cos_theta - x1 * sin_theta;
            } else {
                const float x0 = sc[h] * qt[h * QT + dp] * wp;
                const float x1 = sc[h] * x[h] * wd;
                v = x0 * sin_theta + x1 * cos_theta;
            }
            x[h] = v;
            qm = fmaxf(qm, fabsf(v));
        }
    }
}

// PASS (#1237, without CODES): one position pass of legion_qsa_attn's pass_r / pass_k. The
// CTA runs its token's chunks [cb, ce) (cb: the first chunk whose first position is at least
// pass_k * pass_r, ce: the same for the next pass), with the same boundaries and order as one
// pass. A CTA after the token's first that ran chunks takes the running max and sum from
// pass_ml and the unscaled output from its rows of dst (F32 values stored and loaded exactly;
// the zero padding rows past G are not kept, and no real row reads them), and a pass that does
// not end the selection stores them back instead of the output. So the output has the
// one-pass bits.
template <int HD, int VAR, bool CODES = false, bool QN = false, bool PASS = false>
__global__ void __launch_bounds__(THREADS, 2) attn_gw_kernel(legion_qsa_attn p) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    GbSmem<HD> & S = *reinterpret_cast<GbSmem<HD> *>(smem_raw);
    constexpr int NW = THREADS / 32;          // warps
    constexpr int PIECES = HD * 2 / 16;       // 16-byte pieces per K or V row
    constexpr int KR = MCH / NW;              // K rows (score cells) per warp
    constexpr int DW = HD / NW;               // p.v dims per warp
    constexpr int VP = DW * 2 / 16;           // 16-byte pieces of a V row per warp
    constexpr int KPL = KR * PIECES / 32;     // K pieces per lane
    constexpr int VPL = MCH * VP / 32;        // V pieces per lane
    constexpr int NT = DW / 8;                // p.v n-tiles per warp
    constexpr int KS = HD / 16;               // score K steps
    static_assert(MCH == 32 && KR == 8, "one lane per chunk row, 8 score cells per warp");
    static_assert(KR * PIECES % 32 == 0 && MCH * VP % 32 == 0, "copy layout");
    static_assert(NT % 2 == 0 && KS % 2 == 0, "ldmatrix x4 pairs");
    const int tok = gw_token<VAR>(), kvh = blockIdx.y;
    const int G = p.n_head / p.n_head_kv;
    const int s = tok / p.n_tok, ti = tok % p.n_tok;
    const char * qb = (const char *) p.q + (size_t) s * p.q_nb3 + (size_t) ti * p.q_nb2 +
                      (size_t) kvh * G * p.q_nb1;
    float * out = p.dst + ((size_t) tok * p.n_head + (size_t) kvh * G) * HD;
    const int32_t * sel = p.sel + (size_t) tok * p.sel_row;
    const int n = sel[0];
    const int32_t * ids = sel + 1;
    const int32_t * table = p.table + (size_t) s * p.table_width;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    static_assert(!(PASS && CODES), "position passes write the output, not codes");

    // The selection's entries this launch runs: [c_begin, c_end), whole chunks of one pass.
    int c_begin = 0, c_end = n;
    [[maybe_unused]] bool resume = false, finish = true;
    [[maybe_unused]] const size_t item = (size_t) kvh * gridDim.x + tok;
    if constexpr (PASS) {
        // The first chunk whose first position is at least `lo` (every warp finds the same).
        const int nch = (n + MCH - 1) / MCH;
        auto first_at = [&](long long lo) {
            for (int c = 0; c < nch; c += 32) {
                const bool at = c + lane < nch && __ldg(ids + (size_t) (c + lane) * MCH) >= lo;
                const unsigned b = __ballot_sync(0xffffffffu, at);
                if (b != 0) {
                    return c + __ffs(b) - 1;
                }
            }
            return nch;
        };
        const long long lo = (long long) p.pass_k * p.pass_r;
        const int cb = p.pass_k == 0 ? 0 : first_at(lo);
        const int ce = first_at(lo + p.pass_r);
        // Nothing here: chunks of other passes (an empty selection ends in pass 0).
        if (cb == ce && !(n == 0 && p.pass_k == 0)) {
            return;
        }
        c_begin = cb * MCH;
        c_end = min(n, ce * MCH);
        resume = cb > 0;
        finish = ce == nch;
    }

    // Lane l: the position of row l of the chunk at c0 (-1 past the selection), its cell.
    auto pos_at = [&](int c0) { return c0 + lane < n ? ld_issue(ids + c0 + lane) : -1; };
    auto cell_of = [&](int pos) {
        return pos < 0 ? -1 : ld_issue(table + pos / BLK) * BLK + pos % BLK;
    };
    // This warp's K rows / V dims of the chunk whose cells `cell` holds (lane = row); cells past
    // the selection are zeros.
    auto issue_k = [&](int cell) {
        __syncwarp();
#pragma unroll
        for (int i = 0; i < KPL; ++i) {
            const int q = lane + 32 * i, c = warp * KR + q / PIECES, pc = q % PIECES;
            const int cl = __shfl_sync(0xffffffffu, cell, c);
            const bool valid = cl >= 0;
            const long long r = valid ? (long long) cl * p.kv_row + (long long) kvh * HD : 0;
            if constexpr ((VAR & GW_CAK) != 0) {
                cp_async16_l1(&S.k[c][pc * 8], reinterpret_cast<const uint4 *>(p.k + r) + pc, valid);
            } else {
                cp_async16(&S.k[c][pc * 8], reinterpret_cast<const uint4 *>(p.k + r) + pc, valid);
            }
        }
        cp_async_commit();
    };
    auto issue_v = [&](int cell) {
        __syncwarp();
#pragma unroll
        for (int i = 0; i < VPL; ++i) {
            const int q = lane + 32 * i, c = q / VP, pc = warp * VP + q % VP;
            const int cl = __shfl_sync(0xffffffffu, cell, c);
            const bool valid = cl >= 0;
            const long long r = valid ? (long long) cl * p.kv_row + (long long) kvh * HD : 0;
            if constexpr ((VAR & GW_CAV) != 0) {
                cp_async16_l1(&S.v[c][pc * 8], reinterpret_cast<const uint4 *>(p.v + r) + pc, valid);
            } else {
                cp_async16(&S.v[c][pc * 8], reinterpret_cast<const uint4 *>(p.v + r) + pc, valid);
            }
        }
        cp_async_commit();
    };
    int pos_n = -1;  // the next chunk's positions
    [[maybe_unused]] int cell_0 = -1;  // QN: the first chunk's V comes after the q tile
    if (c_begin < c_end) {
        const int cell0 = cell_of(pos_at(c_begin));
        issue_k(cell0);
        if constexpr (QN) {
            cell_0 = cell0;
        } else {
            issue_v(cell0);
        }
        pos_n = pos_at(c_begin + MCH);
    }

    // QN: the norm's scale per head and the RoPE's cos / sin per pair in S.s (no chunk's scores
    // are written before the barrier after the fragments), the q tile in S.v (the first chunk's
    // V is issued after that barrier). Each value is made once: thread t takes columns t and
    // t + HD / 2 of every head (so warp w the 32-column segments w and w + NW, as ggml's warps).
    constexpr int QSEG = HD / 32;                  // a row's 32-column segments (ggml's warps)
    constexpr int QT = GbSmem<HD>::R;              // floats per q tile row: conflict-free float2s
    [[maybe_unused]] float * const qn_seg = &S.s[0][0];              // [ROWS][QSEG]: the sums
    [[maybe_unused]] float * const qn_scale = qn_seg + ROWS * QSEG;  // [ROWS]
    [[maybe_unused]] float * const qn_cs = qn_scale + ROWS;  // [HD]: pair i's cos at i, sin at HD/2+i
    [[maybe_unused]] float * const qn_t = reinterpret_cast<float *>(&S.v[0][0]);  // [ROWS][QT]
    float qm = 0.0f;
    if constexpr (QN) {
        static_assert(HD == 256, "ggml's rms_norm block of 256 threads: one column each");
        static_assert(ROWS * QSEG + ROWS + HD <= ROWS * (MCH + 4), "the tables fit in S.s");
        static_assert(ROWS == 4 * NW && QSEG == 2 * NW, "4 heads of 8 lanes per warp, 2 segments");
        static_assert(2 * THREADS == HD, "two columns per thread");
        static_assert(ROWS * QT * sizeof(float) <= sizeof(S.v), "the q tile fits in S.v");
        if (t < p.qn_rot / 2) {
            float c, sn;
            qn_rope_cs(p, tok, t, c, sn);
            qn_cs[t] = c;
            qn_cs[HD / 2 + t] = sn;
        }
        float xa[ROWS], xb[ROWS];  // columns t and t + HD / 2
#pragma unroll
        for (int h = 0; h < ROWS; ++h) {
            const float * xr = (const float *) (qb + (size_t) h * p.q_nb1);
            xa[h] = h < G ? xr[t] : 0.0f;
            xb[h] = h < G ? xr[t + HD / 2] : 0.0f;
        }
#pragma unroll
        for (int h = 0; h < ROWS; ++h) {
            if (h < G) {
                qn_t[h * QT + t] = xa[h];
                qn_t[h * QT + t + HD / 2] = xb[h];
                float ta = 0.0f, tb = 0.0f;
                ta += xa[h] * xa[h];
                tb += xb[h] * xb[h];
                ta = qn_butterfly<32>(ta);
                tb = qn_butterfly<32>(tb);
                if (lane == 0) {
                    qn_seg[h * QSEG + warp] = ta;
                    qn_seg[h * QSEG + warp + NW] = tb;
                }
            }
        }
        __syncthreads();
        // block_reduce's second butterfly: lanes 8-31 hold zeros there, so offsets 16 and 8
        // add +0 to lanes 0-7 (the sums are not -0), and 4, 2, 1 are these.
        {
            const int h = warp * 4 + lane / 8;
            float v = h < G ? qn_seg[h * QSEG + lane % 8] : 0.0f;
            v = qn_butterfly<8>(v);
            if (lane % 8 == 0 && h < G) {
                const float mean = v / p.head_dim;
                qn_scale[h] = rsqrtf(mean + p.qn_eps);
            }
        }
        __syncthreads();
        qn_column<HD, ROWS, QT>(xa, G, p.qn_w, qn_scale, qn_cs, qn_t, p.qn_rot, t, qm);
        qn_column<HD, ROWS, QT>(xb, G, p.qn_w, qn_scale, qn_cs, qn_t, p.qn_rot, t + HD / 2, qm);
        __syncthreads();  // every raw value read: the tile takes the final ones
#pragma unroll
        for (int h = 0; h < ROWS; ++h) {
            if (h < G) {
                qn_t[h * QT + t] = xa[h];
                qn_t[h * QT + t + HD / 2] = xb[h];
            }
        }
    } else {
        // q: as attn_gb_kernel.
        for (int i = t; i < G * HD; i += THREADS) {
            qm = fmaxf(qm,
                       fabsf(*(const float *) (qb + (size_t) (i / HD) * p.q_nb1 + (i % HD) * 4)));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    }
    if (lane == 0) {
        S.qmax[warp] = qm;
    }
    if (t < ROWS) {
        if (PASS && resume) {
            S.mrow[t] = p.pass_ml[item * 2 * ROWS + t];
            S.lsum[t] = p.pass_ml[item * 2 * ROWS + ROWS + t];
        } else {
            S.mrow[t] = -INFINITY;
            S.lsum[t] = 0.0f;
        }
    }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) {
        frexpf(qm, &qe);  // qm < 2^qe
    }
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(p.scale_log2, qe - 14);
    uint32_t qh[KS][4], ql[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = gid + 8 * (i & 1), d = ks * 16 + 2 * tig + 8 * (i >> 1);
            float x0, x1;
            if constexpr (QN) {
                // The tile's rows past G are not written.
                const float2 q2 = h < G ? *reinterpret_cast<const float2 *>(&qn_t[h * QT + d])
                                        : make_float2(0.0f, 0.0f);
                x0 = h < G ? q2.x * qup : 0.0f;
                x1 = h < G ? q2.y * qup : 0.0f;
            } else {
                const float * qr = (const float *) (qb + (size_t) h * p.q_nb1) + d;
                x0 = h < G ? qr[0] * qup : 0.0f;
                x1 = h < G ? qr[1] * qup : 0.0f;
            }
            const __half h0 = __float2half_rn(x0), h1 = __float2half_rn(x1);
            const __half2 hi = __halves2half2(h0, h1);
            const __half2 lo = __halves2half2(__float2half_rn(x0 - __half2float(h0)),
                                              __float2half_rn(x1 - __half2float(h1)));
            qh[ks][i] = *reinterpret_cast<const uint32_t *>(&hi);
            ql[ks][i] = *reinterpret_cast<const uint32_t *>(&lo);
        }
    }
    if constexpr (QN) {
        __syncthreads();  // every warp's fragments built: the scores may write S.s, V S.v
        if (c_begin < c_end) {
            issue_v(cell_0);
        }
    }

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    }
    if constexpr (PASS) {
        // The earlier passes' unscaled output (the real rows; padding rows restart at zero).
        if (resume) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int d = warp * DW + j * 8 + 2 * tig;
                if (gid < G) {
                    const float2 a = *reinterpret_cast<const float2 *>(out + (size_t) gid * HD + d);
                    acc[j][0] = a.x;
                    acc[j][1] = a.y;
                }
                if (gid + 8 < G) {
                    const float2 a =
                        *reinterpret_cast<const float2 *>(out + (size_t) (gid + 8) * HD + d);
                    acc[j][2] = a.x;
                    acc[j][3] = a.y;
                }
            }
        }
    }

    for (int c0 = c_begin; c0 < c_end; c0 += MCH) {
        const int nh = min(MCH, n - c0);
        const bool more = c0 + MCH < c_end;
        // The next chunk's cells (their loads land during the scores), and the positions of
        // the one after.
        const int cell_n = cell_of(pos_n);
        pos_n = pos_at(c0 + 2 * MCH);
        if constexpr (CODES) {
            // What the epilogue reads into L2 three chunks before the end (the first chunk of a
            // shorter selection), so it does not wait on DRAM with the CTA's compute done: its
            // gate rows and, in the last kv head's CTA (CTAs launch kv head by kv head, so
            // nearly always its token's last), the other kv heads' gated rows in `dst`. A line
            // written after its prefetch is still read right: L2 holds the write.
            if (c0 + 3 * MCH >= n && (c0 == 0 || c0 + 2 * MCH < n)) {
                constexpr int LINES = HD * 4 / 128;  // 128-byte lines per row
                const float * gt = p.gate + (size_t) tok * p.gate_ld + (size_t) kvh * G * p.gate_hd;
                for (int i = t; i < G * LINES; i += THREADS) {
                    const float * a = gt + (size_t) (i / LINES) * p.gate_hd + (i % LINES) * 32;
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(a));
                }
                if (kvh == p.n_head_kv - 1) {
                    const float * rows = p.dst + (size_t) tok * p.n_head * HD;
                    for (int i = t; i < kvh * G * LINES; i += THREADS) {
                        asm volatile("prefetch.global.L2 [%0];" ::"l"(rows + (size_t) i * 32));
                    }
                }
            }
        }
        // This warp's K rows (its V dims may still be on their way).
        cp_async_wait<1>();
        __syncwarp();
        // scores: warp w = cells 8w..8w+7, every dim
        {
            const int cb = warp * KR;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
            if (cb < nh) {
#pragma unroll
                for (int ks = 0; ks < KS; ks += 2) {
                    uint32_t b[4];
                    ldmatrix_x4(b, &S.k[cb + (lane & 7)][ks * 16 + 8 * (lane >> 3)]);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float tg[4] = {0.f, 0.f, 0.f, 0.f};
                        mma16816(tg, qh[ks + h], b + 2 * h);
                        mma16816(tg, ql[ks + h], b + 2 * h);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            sc[i] += tg[i];
                        }
                    }
                }
            }
            const int c = cb + 2 * tig;
            S.s[gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
        // This warp's K rows are free: the next chunk's come in during the softmax and p.v.
        if (more) {
            issue_k(cell_n);
        }
        __syncthreads();
        // online softmax: as attn_gb_kernel
        {
            constexpr int PER = MCH / 8;
            constexpr float VUP = 16384.0f;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                x[j] = S.s[r][sub * PER + j];
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                sum += e;
                const float pu = e * VUP;
                const __half hi = __float2half_rn(pu);
                S.ph[r][sub * PER + j] = hi;
                S.pl[r][sub * PER + j] = __float2half_rn(pu - __half2float(hi));
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        // This warp's V dims of this chunk (the next chunk's K rows may stay in flight); every
        // warp's p and alpha.
        if (more) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        // p.v: as attn_gb_kernel (each n-tile: the chunk's two K steps, hi then lo, chained from
        // a zero fragment)
        {
            constexpr float VDOWN = 1.0f / 16384.0f;
            float tmp[NT][4];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
            }
            const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lc = 8 * (lane >> 4);
#pragma unroll
            for (int k0 = 0; k0 < MCH; k0 += 16) {
                uint32_t ah[4], al[4];
                ldmatrix_x4(ah, &S.ph[lr][k0 + lc]);
                ldmatrix_x4(al, &S.pl[lr][k0 + lc]);
#pragma unroll
                for (int j = 0; j < NT; j += 2) {
                    uint32_t b[4];
                    ldmatrix_x4_trans(b, &S.v[k0 + lr][warp * DW + j * 8 + lc]);
                    mma16816(tmp[j], ah, b);
                    mma16816(tmp[j], al, b);
                    mma16816(tmp[j + 1], ah, b + 2);
                    mma16816(tmp[j + 1], al, b + 2);
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * VDOWN);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * VDOWN);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * VDOWN);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * VDOWN);
            }
        }
        // This warp's V dims are free: the next chunk's come in during the next scores.
        if (more) {
            issue_v(cell_n);
        }
    }
    if constexpr (PASS) {
        if (!finish) {
            // The next pass's state (every warp's last softmax wrote S before the barrier
            // ahead of the last p.v).
            if (t < ROWS) {
                p.pass_ml[item * 2 * ROWS + t] = S.mrow[t];
                p.pass_ml[item * 2 * ROWS + ROWS + t] = S.lsum[t];
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int d = warp * DW + j * 8 + 2 * tig;
                if (gid < G) {
                    *reinterpret_cast<float2 *>(out + (size_t) gid * HD + d) =
                        make_float2(acc[j][0], acc[j][1]);
                }
                if (gid + 8 < G) {
                    *reinterpret_cast<float2 *>(out + (size_t) (gid + 8) * HD + d) =
                        make_float2(acc[j][2], acc[j][3]);
                }
            }
            return;
        }
    }
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    if constexpr (!CODES) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int d = warp * DW + j * 8 + 2 * tig;
            if (gid < G) {
                *reinterpret_cast<float2 *>(out + (size_t) gid * HD + d) =
                    make_float2(acc[j][0] * i0, acc[j][1] * i0);
            }
            if (gid + 8 < G) {
                *reinterpret_cast<float2 *>(out + (size_t) (gid + 8) * HD + d) =
                    make_float2(acc[j][2] * i1, acc[j][3] * i1);
            }
        }
    } else {
        __shared__ float s_max[NW];
        __shared__ float s_amax;
        __shared__ int s_last;
        // The gated values (fp8_act.cu's gate kind: gate of this head's gate value times the
        // output value), in place of acc, and their amax.
        const float * gt = p.gate + (size_t) tok * p.gate_ld + (size_t) kvh * G * p.gate_hd;
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int d = warp * DW + j * 8 + 2 * tig;
            if (gid < G) {
                const float * g = gt + (size_t) gid * p.gate_hd + d;
                acc[j][0] = fp8_gated(g[0], acc[j][0] * i0, 0);
                acc[j][1] = fp8_gated(g[1], acc[j][1] * i0, 0);
                amax = fmaxf(amax, fabsf(acc[j][0]));
                amax = fmaxf(amax, fabsf(acc[j][1]));
            }
            if (gid + 8 < G) {
                const float * g = gt + (size_t) (gid + 8) * p.gate_hd + d;
                acc[j][2] = fp8_gated(g[0], acc[j][2] * i1, 0);
                acc[j][3] = fp8_gated(g[1], acc[j][3] * i1, 0);
                amax = fmaxf(amax, fabsf(acc[j][2]));
                amax = fmaxf(amax, fabsf(acc[j][3]));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        }
        if (lane == 0) {
            s_max[warp] = amax;
        }
        __syncthreads();
        const unsigned n_tok = gridDim.x;
        unsigned * ticket = p.sync + tok;
        unsigned * done = p.sync + n_tok + tok;
        unsigned * amx = p.sync + 2 * n_tok + tok;
        if (t == 0) {
            float m = s_max[0];
#pragma unroll
            for (int w = 1; w < NW; ++w) {
                m = fmaxf(m, s_max[w]);
            }
            // Non-negative floats order as their bits.
            atomicMax(amx, __float_as_uint(m));
            __threadfence();
            s_last = atomicAdd(ticket, 1u) == (unsigned) p.n_head_kv - 1;
        }
        __syncthreads();
        if (!s_last) {
            // The gated values for the token's last CTA, in the output's layout.
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int d = warp * DW + j * 8 + 2 * tig;
                if (gid < G) {
                    *reinterpret_cast<float2 *>(out + (size_t) gid * HD + d) =
                        make_float2(acc[j][0], acc[j][1]);
                }
                if (gid + 8 < G) {
                    *reinterpret_cast<float2 *>(out + (size_t) (gid + 8) * HD + d) =
                        make_float2(acc[j][2], acc[j][3]);
                }
            }
            __threadfence();
            __syncthreads();
            if (t == 0) {
                atomicAdd(done, 1u);
            }
            return;
        }
        if (t == 0) {
            // Every other CTA of the token took its ticket (so is running): wait for its rows.
            while (atomicAdd(done, 0u) < (unsigned) p.n_head_kv - 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(32);
#endif
            }
            __threadfence();
            s_amax = __uint_as_float(atomicAdd(amx, 0u));
        }
        __syncthreads();
        const float s = fp8_row_scale(s_amax);
        const float inv = fp8_row_inv(s);
        const int k = p.n_head * HD;
        uint8_t * codes = p.codes + (size_t) tok * k;
        uint8_t * own = codes + (size_t) kvh * G * HD;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int d = warp * DW + j * 8 + 2 * tig;
            if (gid < G) {
                *reinterpret_cast<uchar2 *>(own + (size_t) gid * HD + d) =
                    make_uchar2(fp8_code(acc[j][0], inv), fp8_code(acc[j][1], inv));
            }
            if (gid + 8 < G) {
                *reinterpret_cast<uchar2 *>(own + (size_t) (gid + 8) * HD + d) =
                    make_uchar2(fp8_code(acc[j][2], inv), fp8_code(acc[j][3], inv));
            }
        }
        // The other kv heads' values (G * HD of them each, a multiple of 4), through L2.
        const float * rows = p.dst + (size_t) tok * k;
        for (int i = 4 * t; i < k; i += 4 * THREADS) {
            if (i / (G * HD) == kvh) {
                continue;
            }
            const float4 x = __ldcg(reinterpret_cast<const float4 *>(rows + i));
            *reinterpret_cast<uchar4 *>(codes + i) = make_uchar4(
                fp8_code(x.x, inv), fp8_code(x.y, inv), fp8_code(x.z, inv), fp8_code(x.w, inv));
        }
        if (t == 0) {
            p.scales[tok] = s;
        }
    }
}
