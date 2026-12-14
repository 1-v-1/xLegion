//! GLM-5's own op ([`crate::ggml::ExternalOp`]): the one step of the `glm-dsa` graph that the
//! ops it borrows (GLM-5.3-Flash's linear, norms, router and GLU, DeepSeek-V4.1's RoPE,
//! Kimi-K3's MLA attention, Inkling-2's expert products) do not cover. ggml only holds the
//! tensors, views and reshapes; nothing here is a ggml compute op.
//!
//! The CPU implementation is the reference (a copy, so the CUDA kernel's bits are the same);
//! the CUDA kernel is `src/cuda/glm_dsa.cu` ([`cuda`]), launched from Rust.

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

#[cfg(feature = "cuda")]
mod cuda;

static ROWS_CAT: ExternalOp = ExternalOp {
    name: "glm_dsa_rows_cat",
    cpu: cpu_rows_cat,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::rows_cat),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Each row of `a` (F32 `[da, h, n]`) followed by the same row of `b` (F32 `[db, h, n]`): F32
/// `[da + db, h, n]`, contiguous. Both may be strided views with contiguous rows. MLA's
/// absorbed queries: the latent part (`attn_k_b` times the no-RoPE part) and the rotated part,
/// as one row of the cache's width.
pub fn rows_cat<'a>(ctx: &'a Context, a: Tensor<'a>, b: Tensor<'a>) -> Tensor<'a> {
    let [da, h, n, one] = a.ne();
    let [db, hb, nb, oneb] = b.ne();
    assert!(
        h == hb && n == nb && one == 1 && oneb == 1,
        "glm_dsa_rows_cat: {:?} and {:?}",
        a.ne(),
        b.ne()
    );
    assert!(
        a.ty() == types::F32 && b.ty() == types::F32,
        "glm_dsa_rows_cat: F32 in"
    );
    assert!(
        a.nb()[0] == 4 && b.nb()[0] == 4,
        "glm_dsa_rows_cat: contiguous rows"
    );
    ctx.external(&ROWS_CAT, types::F32, [da + db, h, n, 1], &[a, b])
}

/// [`rows_cat`] on the CPU: the rows `ith` of `nth` threads take.
unsafe fn cpu_rows_cat(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    unsafe {
        let (a, b) = (&*dst.src[0], &*dst.src[1]);
        let (da, db) = (a.ne[0] as usize, b.ne[0] as usize);
        let (h, n) = (dst.ne[1] as usize, dst.ne[2] as usize);
        let rows = h * n;
        let per = rows.div_ceil(nth.max(1));
        let (r0, r1) = ((ith * per).min(rows), ((ith + 1) * per).min(rows));
        /// Row `(hd, tok)` of `t`, `len` values.
        unsafe fn row(t: &ffi::ggml_tensor, hd: usize, tok: usize, len: usize) -> &[f32] {
            unsafe {
                std::slice::from_raw_parts(
                    (t.data as *const u8).add(hd * t.nb[1] + tok * t.nb[2]) as *const f32,
                    len,
                )
            }
        }
        for r in r0..r1 {
            let (hd, tok) = (r % h, r / h);
            let o = std::slice::from_raw_parts_mut(
                (dst.data as *mut u8).add(hd * dst.nb[1] + tok * dst.nb[2]) as *mut f32,
                da + db,
            );
            o[..da].copy_from_slice(row(a, hd, tok, da));
            o[da..].copy_from_slice(row(b, hd, tok, db));
        }
    }
}
