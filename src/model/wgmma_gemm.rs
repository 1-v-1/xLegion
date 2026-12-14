//! Hopper prompt GEMMs on warpgroup MMA (`wgmma`) fed by the tensor memory accelerator (#1215;
//! CUDA kernels in `src/cuda/sm90/wgmma_gemm.cu`, sm_90a only). **Untested on hardware**: they
//! were written and compiled without a Hopper GPU, so they run only under
//! `legion serve --hopper-gemm` ([`set_enabled`], off by default) and only on a device of
//! compute capability 9.0 whose binary holds their sm_90a bodies ([`supported`]).
//!
//! `dst[t * m + r] = scale(r, t) * sum_k W[r][k] * X[t][k]` (+ a residual): W `m` rows and X `n`
//! tokens of `k` values, both K-major, BF16 or FP8 E4M3 ([`Kind`]); F32 out, rows fastest, with
//! `src/cuda/fp8_mm.cu`'s W8A8 scale rules. When the flag is on, the FP8 kind takes the W8A8
//! prompt GEMM (`crate::model::fp8`, more than 64 tokens) and the BF16 kind the dense BF16 prompt
//! matmuls of [`crate::model::core::Linear::mul_mat`] (more than [`BF16_MIN_N`] tokens,
//! [`takes_bf16`] / [`mul_mat_bf16`]: an external op on a BF16 cast of the F32 activations, the
//! cast ggml makes for cuBLAS without the flag).
//!
//! The tile shapes, the shared-memory plan, the tile order, the tensor maps' fields
//! ([`map_fields`]) and the wgmma matrix descriptor's fixed bits live here, as plain functions
//! the CPU tests check; the kernel takes the descriptor bits from [`desc_hi`] and mirrors
//! [`tile_of`].

use std::sync::atomic::{AtomicBool, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

/// The element type of both operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// BF16 x BF16, `wgmma .m64n128k16` (128 x 256 tiles).
    Bf16,
    /// FP8 E4M3 x E4M3, `wgmma .m64n128k32` (128 x 128 tiles; each 128-deep K block's sum
    /// promoted into F32 registers).
    E4m3,
}

/// Weight rows per CTA (64 per consumer warpgroup).
pub const BM: i64 = 128;
/// Bytes of one K step of one row: the 128-byte swizzle span.
pub const ROW_BYTES: i64 = 128;
/// Threads per CTA: a producer warpgroup and two consumer warpgroups.
pub const THREADS: u32 = 384;
/// Row tiles per group of [`tile_of`]'s order.
pub const GROUP_M: i32 = 8;
/// The shared memory a block may opt into on compute capability 9.0 (227 KiB), less the 1 KiB
/// the kernels reserve statically.
pub const SMEM_LIMIT: usize = 227 * 1024 - 1024;

impl Kind {
    /// Bytes of one value.
    pub const fn elem_bytes(self) -> i64 {
        match self {
            Kind::Bf16 => 2,
            Kind::E4m3 => 1,
        }
    }

    /// Tokens per CTA.
    pub const fn bn(self) -> i64 {
        match self {
            Kind::Bf16 => 256,
            Kind::E4m3 => 128,
        }
    }

    /// Values of K per stage (one 128-byte row of each operand).
    pub const fn bk(self) -> i64 {
        ROW_BYTES / self.elem_bytes()
    }

    /// Shared-memory stages of the ring.
    pub const fn stages(self) -> usize {
        match self {
            Kind::Bf16 => 4,
            Kind::E4m3 => 6,
        }
    }

    /// Bytes of one stage: the weight tile and the token tile.
    pub const fn stage_bytes(self) -> usize {
        ((BM + self.bn()) * ROW_BYTES) as usize
    }

    /// The kernel's dynamic shared memory: the stages, 1 KiB to align them on swizzle atoms, two
    /// mbarriers per stage (`smem_bytes` in the kernel file, which asserts the same numbers).
    pub const fn smem_bytes(self) -> usize {
        self.stages() * self.stage_bytes() + 1024 + 2 * self.stages() * 8
    }

    /// The `CUtensorMapDataType` of the operands.
    pub const fn tensor_map_type(self) -> u32 {
        match self {
            Kind::Bf16 => 9, // CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
            Kind::E4m3 => 0, // CU_TENSOR_MAP_DATA_TYPE_UINT8
        }
    }

    /// Index of the kernel in `legion_wgmma_gemm_kernels`.
    pub const fn kernel_index(self, res: bool) -> usize {
        (match self {
            Kind::Bf16 => 0,
            Kind::E4m3 => 2,
        }) + res as usize
    }
}

/// The fixed bits of a wgmma shared-memory matrix descriptor for a K-major operand in the
/// 128-byte swizzle (PTX ISA, "Matrix Descriptor Format"): leading-dimension byte offset 16
/// (bits 16-29, in 16-byte units; unused for a swizzled K-major operand whose K slice lies
/// inside one swizzle span), stride byte offset 1,024 (bits 32-45: from one 8-row group to the
/// next, 8 rows x 128 bytes), base offset 0 (bits 49-51: stages start on 1,024-byte atoms),
/// swizzle mode 1 = 128 bytes (bits 62-63). The kernel ORs in the start address (bits 0-13).
pub const fn desc_hi() -> u64 {
    let lbo = 16u64 >> 4;
    let sbo = (8 * ROW_BYTES as u64) >> 4;
    (lbo << 16) | (sbo << 32) | (1u64 << 62)
}

/// The descriptor the kernel builds for shared address `addr` ([`desc_hi`] plus the start
/// address in 16-byte units).
pub const fn desc(addr: u32) -> u64 {
    desc_hi() | ((addr as u64 & 0x3_FFFF) >> 4)
}

/// Where the TMA's 128-byte swizzle puts byte `byte` (0-127) of row `row` of a tile, as a byte
/// offset from the tile's start (1,024-byte aligned): 16-byte chunk `c` of row `r` lands at chunk
/// `c ^ (r % 8)`. The layout wgmma's 128-byte swizzle mode reads.
pub const fn swizzle_128b(row: usize, byte: usize) -> usize {
    row * ROW_BYTES as usize + (((byte / 16) ^ (row % 8)) * 16) + byte % 16
}

/// Tile `pid` of a launch of `tiles_m` x `tiles_n` tiles as (row tile, token tile): groups of
/// [`GROUP_M`] row tiles, walked token tile by token tile, so that a wave's CTAs share weight
/// rows in L2. The kernel's `tile_of`.
pub fn tile_of(pid: i32, tiles_m: i32, tiles_n: i32) -> (i32, i32) {
    let in_group = GROUP_M * tiles_n;
    let first_m = pid / in_group * GROUP_M;
    let group = (tiles_m - first_m).min(GROUP_M);
    (first_m + pid % in_group % group, pid % in_group / group)
}

/// The launch's tiles `(tiles_m, tiles_n)` for `m` rows and `n` tokens.
pub fn tiles(kind: Kind, m: i64, n: i64) -> (i64, i64) {
    ((m + BM - 1) / BM, (n + kind.bn() - 1) / kind.bn())
}

/// Whether the kernels take a GEMM of `k` values, `m` rows and `n` tokens: whole K steps, row
/// strides the TMA accepts (multiples of 16 bytes), coordinates and the tile count in `i32`.
pub fn fits(kind: Kind, k: i64, m: i64, n: i64) -> bool {
    let (tm, tn) = tiles(kind, m, n);
    k > 0
        && m > 0
        && n > 0
        && k % kind.bk() == 0
        && (k * kind.elem_bytes()) % 16 == 0
        && k <= i32::MAX as i64
        && m <= i32::MAX as i64
        && n <= i32::MAX as i64
        && tm.checked_mul(tn).is_some_and(|t| t <= i32::MAX as i64)
}

/// Whether graphs built from now on run the W8A8 and dense BF16 prompt GEMMs on these kernels
/// ([`set_enabled`]).
static ON: AtomicBool = AtomicBool::new(false);

/// Whether the W8A8 FP8 prompt GEMMs (more than 64 tokens) and the dense BF16 prompt matmuls
/// (more than [`BF16_MIN_N`] tokens, [`takes_bf16`]) run on the Hopper wgmma kernels on a device
/// of compute capability 9.0 with an sm_90a binary (`legion serve --hopper-gemm`). Off by
/// default: untested on hardware, and the sums run in another order than the default GEMM's
/// (cuBLAS's for BF16).
pub fn set_enabled(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// [`set_enabled`]'s state.
pub fn enabled() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The dense BF16 matmuls [`takes_bf16`] takes have more than this many tokens: prompt steps,
/// not decode or verify steps (as the FP8 kind's 64).
pub const BF16_MIN_N: i64 = 64;

/// The fields of a 2D tensor map ([`map_fields`]), as `cuTensorMapEncodeTiled` takes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapFields {
    /// `CUtensorMapDataType`.
    pub dtype: u32,
    /// Elements of K, then rows.
    pub dims: [u64; 2],
    /// Bytes from one row to the next.
    pub row_bytes: u64,
    /// The box: elements of K (one 128-byte K step), then rows.
    pub box_dim: [u32; 2],
}

/// The tensor map of `rows` rows of `k` values of `kind`, rows contiguous, in boxes of one
/// 128-byte K step x `box_rows` rows: [`BM`] for the weights, [`Kind::bn`] for the tokens. The
/// launch encodes these with the 128-byte swizzle, zeros past the edges.
pub fn map_fields(kind: Kind, k: i64, rows: i64, box_rows: i64) -> MapFields {
    MapFields {
        dtype: kind.tensor_map_type(),
        dims: [k as u64, rows as u64],
        row_bytes: (k * kind.elem_bytes()) as u64,
        box_dim: [kind.bk() as u32, box_rows as u32],
    }
}

static HOPPER_BF16: ExternalOp = ExternalOp {
    name: "hopper_bf16_gemm",
    cpu: cpu_bf16,
    #[cfg(feature = "cuda")]
    cuda: Some(launch::bf16_op),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Whether `w @ x` fits [`mul_mat_bf16`]'s op by shape: a BF16 matrix `w` (`[k, m]`, contiguous
/// rows) and an F32 `x` (`[k, n]`, contiguous) of more than [`BF16_MIN_N`] tokens that the
/// kernel takes ([`fits`]).
pub fn bf16_fits(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    let [k, m, w2, w3] = w.ne();
    let [xk, n, x2, x3] = x.ne();
    w.ty() == types::BF16
        && x.ty() == types::F32
        && w2 == 1
        && w3 == 1
        && x2 == 1
        && x3 == 1
        && xk == k
        && n > BF16_MIN_N
        && w.nb()[0] == 2
        && w.nb()[1] as i64 == 2 * k
        && x.is_contiguous()
        && fits(Kind::Bf16, k, m, n)
}

/// Whether [`crate::model::core::Linear::mul_mat`] runs the plain BF16 matmul `w @ x` on the
/// Hopper BF16 GEMM ([`mul_mat_bf16`]): `--hopper-gemm` on, [`bf16_fits`], `w` in device memory,
/// and the GPU that holds `w` runs the kernels ([`supported_on`]). That GPU, not the building
/// thread's current device, is the one the node runs on: a pipeline builds every stage's graph
/// on one thread. Off (the default), nothing else is asked.
pub fn takes_bf16(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    bf16_gate(
        enabled() && cfg!(feature = "cuda"),
        || bf16_fits(w, x) && !w.is_host() && !w.is_meta(),
        w.cuda_device(),
        |dev| supported_on(dev).unwrap_or(false),
    )
}

/// [`takes_bf16`]'s decision: `on` (the flag), then the shape (`fits`), then the weight's CUDA
/// device `dev` (none: not on a GPU) through `supported`, asked only for that device.
pub(crate) fn bf16_gate(
    on: bool,
    fits: impl FnOnce() -> bool,
    dev: Option<usize>,
    supported: impl FnOnce(usize) -> bool,
) -> bool {
    on && fits() && dev.is_some_and(supported)
}

/// `w @ x` ([`bf16_fits`]) as one op on the Hopper BF16 GEMM: F32 `[m, n]`. It reads the BF16
/// cast of `x` that the step's other matmuls of `x` share ([`Context::cast_shared`]; ggml rounds
/// F32 activations to BF16 the same way for cuBLAS). The CPU implementation is the reference
/// (F32 sums in k order) for tests.
pub fn mul_mat_bf16<'a>(ctx: &'a Context, w: Tensor<'a>, x: Tensor<'a>) -> Tensor<'a> {
    assert!(bf16_fits(w, x), "hopper_bf16_gemm: shapes");
    let xb = ctx.cast_shared(x, types::BF16);
    ctx.external(
        &HOPPER_BF16,
        types::F32,
        [w.ne()[1], x.ne()[1], 1, 1],
        &[xb, w],
    )
}

/// The value of BF16 bits.
fn bf16_value(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// [`HOPPER_BF16`] on the CPU: F32 sums of the BF16 products in k order, rows split over the
/// threads.
///
/// # Safety
/// A node made by [`mul_mat_bf16`], host tensors.
unsafe fn cpu_bf16(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: the caller's.
    unsafe {
        let (x, w) = (&*dst.src[0], &*dst.src[1]);
        let (k, m, n) = (x.ne[0] as usize, w.ne[1] as usize, x.ne[1] as usize);
        let out = dst.data as *mut f32;
        for r in (ith..m).step_by(nth) {
            let row = (w.data as *const u8).add(r * w.nb[1]) as *const u16;
            for t in 0..n {
                let col = (x.data as *const u8).add(t * x.nb[1]) as *const u16;
                let mut s = 0f32;
                for c in 0..k {
                    s += bf16_value(*row.add(c)) * bf16_value(*col.add(c));
                }
                *out.add(t * m + r) = s;
            }
        }
    }
}

/// The kernels' argument block (`legion_wgmma_gemm` in the kernel file).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Args {
    pub dst: *mut f32,
    pub res: *const f32,
    pub scale: *const f32,
    pub wscale: *const f32,
    pub k: i64,
    pub m: i64,
    pub n: i64,
    pub scale_stride: i64,
    pub wscale_stride: i64,
    pub desc_hi: u64,
    pub tiles_m: i32,
    pub tiles_n: i32,
}

/// Whether CUDA device `dev` runs the kernels: compute capability 9.0 and an sm_90a binary
/// ([`supported`] for a device that need not be current; the current one is kept).
pub fn supported_on(dev: usize) -> Result<bool, String> {
    #[cfg(feature = "cuda")]
    {
        launch::supported_on(dev)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = dev;
        Ok(false)
    }
}

/// Whether the current device runs the kernels: compute capability 9.0 and an sm_90a binary.
pub fn supported() -> Result<bool, String> {
    #[cfg(feature = "cuda")]
    {
        launch::supported()
    }
    #[cfg(not(feature = "cuda"))]
    Ok(false)
}

/// `dst = scale * (w . x) (+ res)` on the current device and `stream`: `w` `m` rows and `x` `n`
/// tokens of `k` values of `kind` (device pointers, rows `k` values apart), `a`'s outputs and
/// scales. `Ok(false)`: not launched (the device, the binary or the shape does not allow it;
/// nothing was written).
///
/// # Safety
/// The pointers are device memory of the current device, large enough for the shapes.
#[cfg(feature = "cuda")]
pub unsafe fn run(
    kind: Kind,
    w: *const u8,
    x: *const u8,
    a: &mut Args,
    stream: *mut std::os::raw::c_void,
) -> Result<bool, String> {
    // SAFETY: the caller's contract.
    unsafe { launch::run(kind, w, x, a, stream) }
}

#[cfg(feature = "cuda")]
pub(crate) mod launch {
    use std::os::raw::{c_int, c_void};
    use std::sync::atomic::{AtomicI8, Ordering};

    use super::{Args, BM, Kind, ROW_BYTES, THREADS, desc_hi, fits, map_fields, tiles};
    use crate::ggml::ffi;
    use crate::hw::cuda_probe;

    /// `dim3`.
    #[repr(C)]
    pub(crate) struct Dim3 {
        pub(crate) x: u32,
        pub(crate) y: u32,
        pub(crate) z: u32,
    }

    /// `CUtensorMap`: 128 opaque bytes, 64-byte aligned.
    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    pub(crate) struct TensorMap([u64; 16]);

    /// `legion_wgmma_maps`: the weights' and the activations' tensor maps.
    #[repr(C, align(64))]
    struct Maps {
        w: TensorMap,
        x: TensorMap,
    }

    /// The head of `cudaFuncAttributes`.
    #[repr(C)]
    struct FuncAttributes {
        shared: usize,
        constant: usize,
        local: usize,
        max_threads: c_int,
        regs: c_int,
        ptx_version: c_int,
        binary_version: c_int,
        rest: [u8; 256],
    }

    unsafe extern "C" {
        /// The kernels' host stubs: BF16, BF16 + residual, E4M3, E4M3 + residual.
        static legion_wgmma_gemm_kernels: [*const c_void; 4];
        /// Static shared memory only in its sm_90a body (see the kernel file).
        static legion_wgmma_gemm_probe: *const c_void;
        pub(crate) fn cudaLaunchKernel(
            func: *const c_void,
            grid: Dim3,
            block: Dim3,
            args: *mut *mut c_void,
            shared: usize,
            stream: *mut c_void,
        ) -> c_int;
        fn cudaGetDevice(device: *mut c_int) -> c_int;
        fn cudaSetDevice(device: c_int) -> c_int;
        fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, device: c_int) -> c_int;
        fn cudaFuncGetAttributes(attr: *mut FuncAttributes, func: *const c_void) -> c_int;
        pub(crate) fn cudaFuncSetAttribute(func: *const c_void, attr: c_int, value: c_int)
        -> c_int;
        fn cuTensorMapEncodeTiled(
            map: *mut TensorMap,
            dtype: u32,
            rank: u32,
            addr: *mut c_void,
            dims: *const u64,
            strides: *const u64,
            box_dim: *const u32,
            elem_strides: *const u32,
            interleave: u32,
            swizzle: u32,
            l2: u32,
            oob: u32,
        ) -> c_int;
    }

    const DEV_ATTR_CC_MAJOR: c_int = 75;
    const DEV_ATTR_CC_MINOR: c_int = 76;
    pub(crate) const FUNC_ATTR_MAX_DYNAMIC_SHARED: c_int = 8;
    const SWIZZLE_128B: u32 = 3;
    const L2_PROMOTION_256B: u32 = 3;
    /// `CU_TENSOR_MAP_DATA_TYPE_FLOAT16`.
    pub(crate) const TENSOR_MAP_F16: u32 = 6;

    /// Devices the caches below cover.
    const DEVICES: usize = 64;

    /// Per device: 0 not yet asked, 1 runs the kernels, -1 does not.
    static SUPPORTED: [AtomicI8; DEVICES] = [const { AtomicI8::new(0) }; DEVICES];
    /// Per device and kernel: the shared-memory opt-in, 0 not yet, 1 done, -1 refused.
    static SMEM: [[AtomicI8; 4]; DEVICES] = [const { [const { AtomicI8::new(0) }; 4] }; DEVICES];

    pub(crate) fn current() -> Result<usize, String> {
        let mut dev: c_int = 0;
        // SAFETY: a plain query.
        cuda_probe::required("Hopper current device", || unsafe {
            cudaGetDevice(&mut dev)
        })?;
        if !(0..DEVICES as c_int).contains(&dev) {
            return Err(format!("Hopper device {dev} exceeds capability cache"));
        }
        Ok(dev as usize)
    }

    /// Compute capability 9.0 exactly (wgmma and setmaxnreg are sm_90a instructions, which
    /// no later GPU runs) and the sm_90a bodies in the binary (the probe's static shared memory;
    /// a plain sm_90 build has trap stubs there). Asked once per device, no launch.
    pub(super) fn supported() -> Result<bool, String> {
        supported_on(current()?)
    }

    /// [`supported`] for CUDA device `dev`, whichever device is current: the binary's image is
    /// asked with `dev` made current for the query (the runtime picks a kernel's image by the
    /// current device), the previous device restored after it.
    pub(super) fn supported_on(dev: usize) -> Result<bool, String> {
        if dev >= DEVICES {
            return Err(format!("Hopper device {dev} exceeds capability cache"));
        }
        let slot = &SUPPORTED[dev];
        let mut s = slot.load(Ordering::Relaxed);
        if s == 0 {
            // SAFETY: plain queries of device `dev` and of a kernel of this binary.
            let ok = unsafe {
                let (mut major, mut minor) = (0, 0);
                let mut fa: FuncAttributes = std::mem::zeroed();
                cuda_probe::required("Hopper compute capability major", || {
                    cudaDeviceGetAttribute(&mut major, DEV_ATTR_CC_MAJOR, dev as c_int)
                })?;
                cuda_probe::required("Hopper compute capability minor", || {
                    cudaDeviceGetAttribute(&mut minor, DEV_ATTR_CC_MINOR, dev as c_int)
                })?;
                if (major, minor) != (9, 0) {
                    tracing::warn!(
                        dev,
                        major,
                        minor,
                        "Hopper WGMMA requires compute capability 9.0; using fallback"
                    );
                    false
                } else {
                    let prev = current()?;
                    if prev != dev {
                        cuda_probe::required("Hopper set device", || cudaSetDevice(dev as c_int))?;
                    }
                    let probed = cuda_probe::check("Hopper WGMMA image", &[98, 209], || {
                        cudaFuncGetAttributes(&mut fa, legion_wgmma_gemm_probe)
                    });
                    if prev != dev {
                        cuda_probe::required("Hopper restore device", || {
                            cudaSetDevice(prev as c_int)
                        })?;
                    }
                    let image = probed? && fa.shared > 0;
                    if !image {
                        tracing::warn!(
                            dev,
                            "Hopper WGMMA sm_90a image unavailable; --hopper-gemm and --hopper-attn use fallback kernels; rebuild with CMAKE_CUDA_ARCHITECTURES=90a"
                        );
                    }
                    image
                }
            };
            s = if ok { 1 } else { -1 };
            slot.store(s, Ordering::Relaxed);
        }
        Ok(s > 0)
    }

    fn opt_in(dev: usize, i: usize, bytes: usize) -> Result<bool, String> {
        let slot = &SMEM[dev][i];
        let mut s = slot.load(Ordering::Relaxed);
        if s == 0 {
            // SAFETY: a kernel of the table and its shared memory size.
            s = unsafe {
                if cuda_probe::check("Hopper GEMM shared memory", &[1, 98, 209, 801], || {
                    cudaFuncSetAttribute(
                        legion_wgmma_gemm_kernels[i],
                        FUNC_ATTR_MAX_DYNAMIC_SHARED,
                        bytes as c_int,
                    )
                })? {
                    1
                } else {
                    -1
                }
            };
            slot.store(s, Ordering::Relaxed);
        }
        Ok(s > 0)
    }

    /// The tensor map of `rows` rows of `k` values of `kind` at `base`, in boxes of one 128-byte
    /// K step x `box_rows` rows, 128-byte swizzle, zeros past the edges; `None` where the driver
    /// refuses it.
    fn map(
        kind: Kind,
        base: *const u8,
        k: i64,
        rows: i64,
        box_rows: i64,
    ) -> Result<Option<TensorMap>, String> {
        let f = map_fields(kind, k, rows, box_rows);
        map_2d(
            f.dtype,
            base,
            f.dims[0],
            f.dims[1],
            f.row_bytes,
            f.box_dim[0],
            f.box_dim[1],
        )
    }

    /// The tensor map of `rows` rows of `inner` elements of type `dtype` (`CUtensorMapDataType`)
    /// at `base`, `row_bytes` apart, in boxes of `box_inner` x `box_rows`, 128-byte swizzle, zeros
    /// past the edges; `None` where the driver refuses it (the alignment and stride rules of
    /// `cuTensorMapEncodeTiled`: 16-byte base and row stride).
    pub(crate) fn map_2d(
        dtype: u32,
        base: *const u8,
        inner: u64,
        rows: u64,
        row_bytes: u64,
        box_inner: u32,
        box_rows: u32,
    ) -> Result<Option<TensorMap>, String> {
        if (base as usize) % 16 != 0 || row_bytes % 16 != 0 {
            tracing::warn!(
                "Hopper tensor map requires 16-byte base and row alignment; using fallback"
            );
            return Ok(None);
        }
        let mut m = TensorMap([0; 16]);
        let dims = [inner, rows];
        let strides = [row_bytes];
        let box_dim = [box_inner, box_rows];
        let elem = [1u32, 1];
        // SAFETY: arrays of the rank's lengths; the driver only encodes the address.
        let r = unsafe {
            cuTensorMapEncodeTiled(
                &mut m,
                dtype,
                2,
                base as *mut c_void,
                dims.as_ptr(),
                strides.as_ptr(),
                box_dim.as_ptr(),
                elem.as_ptr(),
                0,
                SWIZZLE_128B,
                L2_PROMOTION_256B,
                0,
            )
        };
        match r {
            0 => Ok(Some(m)),
            // CUDA_ERROR_INVALID_VALUE / CUDA_ERROR_NOT_SUPPORTED: a map the driver cannot encode.
            1 | 801 => {
                tracing::warn!(
                    code = r,
                    "Hopper cuTensorMapEncodeTiled refused the layout; using fallback"
                );
                Ok(None)
            }
            _ => Err(format!(
                "Hopper cuTensorMapEncodeTiled: CUDA driver error {r}"
            )),
        }
    }

    pub(super) unsafe fn run(
        kind: Kind,
        w: *const u8,
        x: *const u8,
        a: &mut Args,
        stream: *mut c_void,
    ) -> Result<bool, String> {
        debug_assert_eq!(ROW_BYTES, kind.bk() * kind.elem_bytes());
        if !fits(kind, a.k, a.m, a.n) || !supported()? {
            return Ok(false);
        }
        let dev = current()?;
        let i = kind.kernel_index(!a.res.is_null());
        if !opt_in(dev, i, kind.smem_bytes())? {
            return Ok(false);
        }
        let (Some(mw), Some(mx)) = (
            map(kind, w, a.k, a.m, BM)?,
            map(kind, x, a.k, a.n, kind.bn())?,
        ) else {
            return Ok(false);
        };
        let mut maps = Maps { w: mw, x: mx };
        let (tm, tn) = tiles(kind, a.m, a.n);
        a.desc_hi = desc_hi();
        a.tiles_m = tm as i32;
        a.tiles_n = tn as i32;
        let grid = Dim3 {
            x: (tm * tn) as u32,
            y: 1,
            z: 1,
        };
        let block = Dim3 {
            x: THREADS,
            y: 1,
            z: 1,
        };
        let mut argv = [
            (a as *mut Args).cast::<c_void>(),
            (&mut maps as *mut Maps).cast::<c_void>(),
        ];
        // SAFETY: the kernel's parameters (the argument block and the maps, copied at launch);
        // the pointers are the caller's device memory.
        match unsafe {
            cudaLaunchKernel(
                legion_wgmma_gemm_kernels[i],
                grid,
                block,
                argv.as_mut_ptr(),
                kind.smem_bytes(),
                stream,
            )
        } {
            0 => Ok(true),
            e => Err(format!("wgmma_gemm: CUDA launch error {e}")),
        }
    }

    /// [`super::HOPPER_BF16`] on CUDA: the BF16 kernel, no scales, no residual. The graph took
    /// the op only where the shape fits and the device runs the kernels ([`super::takes_bf16`]),
    /// so a refusal here (the shared-memory opt-in or a tensor map) is an error: there is no
    /// default kernel to hand the op back to.
    ///
    /// # Safety
    /// A node made by [`super::mul_mat_bf16`], device tensors of the stream's device.
    pub(super) unsafe fn bf16_op(
        dst: &ffi::ggml_tensor,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // SAFETY: the caller's.
        let (x, w) = unsafe { (&*dst.src[0], &*dst.src[1]) };
        let mut a = Args {
            dst: dst.data as *mut f32,
            res: std::ptr::null(),
            scale: std::ptr::null(),
            wscale: std::ptr::null(),
            k: x.ne[0],
            m: w.ne[1],
            n: x.ne[1],
            scale_stride: 0,
            wscale_stride: 0,
            desc_hi: 0,
            tiles_m: 0,
            tiles_n: 0,
        };
        // SAFETY: the node's device tensors: `w` `m` rows and `x` `n` tokens of `k` BF16 values,
        // rows contiguous (`bf16_fits`), `dst` F32 `[m, n]`.
        if unsafe {
            run(
                Kind::Bf16,
                w.data as *const u8,
                x.data as *const u8,
                &mut a,
                stream,
            )
        }? {
            Ok(())
        } else {
            Err(format!(
                "hopper_bf16_gemm: the Hopper GEMM refused {} x {} x {} (shared memory or tensor map); run without --hopper-gemm",
                a.k, a.m, a.n
            ))
        }
    }
}

#[cfg(test)]
mod tests;
