//! The CUDA side of the ops: the kernels of `src/cuda/kimik3.cu`, launched from here with
//! `cudaLaunchKernel`, each taking its node described generically (data, shape, byte strides,
//! type) and its external params.

use std::os::raw::c_void;

use crate::ggml::{external_params, ffi};

const MAX_SRC: usize = 10;
const _: () = assert!(ffi::GGML_MAX_SRC as usize == MAX_SRC);

/// `legion_kimi_args` of `src/cuda/kimik3.cu`.
#[repr(C)]
struct Args {
    dst: *mut c_void,
    ne: [i64; 4],
    nb: [i64; 4],
    src: [*const c_void; MAX_SRC],
    src_ne: [[i64; 4]; MAX_SRC],
    src_nb: [[i64; 4]; MAX_SRC],
    src_type: [i32; MAX_SRC],
    n_src: i32,
    params: [i32; 8],
}

/// `dim3`.
#[repr(C)]
struct Dim3 {
    x: u32,
    y: u32,
    z: u32,
}

fn dim(x: i64, y: i64) -> Dim3 {
    Dim3 {
        x: x as u32,
        y: y as u32,
        z: 1,
    }
}

unsafe extern "C" {
    /// The kernels as the CUDA runtime knows them (their host stubs' addresses), in
    /// [`Kernel`] order.
    static legion_kimi_kernels: [*const c_void; 4];
    fn cudaLaunchKernel(
        func: *const c_void,
        grid: Dim3,
        block: Dim3,
        args: *mut *mut c_void,
        shared: usize,
        stream: *mut c_void,
    ) -> i32;
}

/// The kernels' order in `legion_kimi_kernels`.
#[derive(Clone, Copy)]
enum Kernel {
    Situ,
    ResMix,
    ResPush,
    Attn,
}

/// The attention kernel's threads (`ATTN_THREADS`).
const ATTN_THREADS: u32 = 128;

/// The node `dst` as the kernels read it.
unsafe fn args(dst: &ffi::ggml_tensor) -> Args {
    let mut a = Args {
        dst: dst.data,
        ne: dst.ne,
        nb: dst.nb.map(|b| b as i64),
        src: [std::ptr::null(); MAX_SRC],
        src_ne: [[0; 4]; MAX_SRC],
        src_nb: [[0; 4]; MAX_SRC],
        src_type: [0; MAX_SRC],
        n_src: 0,
        params: [0; 8],
    };
    for (i, &s) in dst.src.iter().enumerate() {
        if s.is_null() {
            break;
        }
        // SAFETY: the node's sources are valid tensors.
        let s = unsafe { &*s };
        a.src[i] = s.data;
        a.src_ne[i] = s.ne;
        a.src_nb[i] = s.nb.map(|b| b as i64);
        a.src_type[i] = s.type_ as i32;
        a.n_src = i as i32 + 1;
    }
    let p = external_params(dst);
    let n = p.len().min(8);
    a.params[..n].copy_from_slice(&p[..n]);
    a
}

/// Enqueues kernel `k` for the node `dst` on `stream`; nothing for an empty grid.
unsafe fn launch(
    k: Kernel,
    name: &str,
    dst: &ffi::ggml_tensor,
    grid: Dim3,
    block: u32,
    stream: *mut c_void,
) -> Result<(), String> {
    if grid.x == 0 || grid.y == 0 {
        return Ok(());
    }
    // SAFETY: device tensors of the stream's device; the kernel reads `a` from the launch's
    // copy of its argument.
    unsafe {
        let mut a = args(dst);
        let mut argv = [(&raw mut a).cast::<c_void>()];
        match cudaLaunchKernel(
            legion_kimi_kernels[k as usize],
            grid,
            dim(block as i64, 1),
            argv.as_mut_ptr(),
            0,
            stream,
        ) {
            0 => Ok(()),
            e => Err(format!("{name}: CUDA error {e}")),
        }
    }
}

/// Blocks of 256 threads for an elementwise pass over `n` values (grid-stride beyond).
fn flat(n: i64) -> Dim3 {
    dim(((n + 255) / 256).clamp(1, 65_535), 1)
}

fn elements(dst: &ffi::ggml_tensor) -> i64 {
    dst.ne.iter().product()
}

pub(super) unsafe fn situ(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node of this op, in device memory.
    unsafe {
        launch(
            Kernel::Situ,
            "kimi_situ",
            dst,
            flat(elements(dst)),
            256,
            stream,
        )
    }
}

pub(super) unsafe fn res_mix(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node of this op, in device memory.
    unsafe {
        launch(
            Kernel::ResMix,
            "kimi_res_mix",
            dst,
            dim(dst.ne[1], 1),
            256,
            stream,
        )
    }
}

pub(super) unsafe fn res_push(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node of this op, in device memory.
    unsafe {
        launch(
            Kernel::ResPush,
            "kimi_res_push",
            dst,
            flat(elements(dst)),
            256,
            stream,
        )
    }
}

pub(super) unsafe fn attn(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node of this op, in device memory.
    unsafe {
        launch(
            Kernel::Attn,
            "kimi_attn",
            dst,
            dim(dst.ne[2], dst.ne[1]),
            ATTN_THREADS,
            stream,
        )
    }
}
