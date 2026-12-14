//! The CUDA side of the op: the kernel of `src/cuda/glm_dsa.cu`, launched from here with
//! `cudaLaunchKernel`, its node described generically (data, shape, byte strides) as in
//! `legion_glm_dsa_args`.

use std::os::raw::c_void;

use crate::ggml::ffi;

/// `legion_glm_dsa_args` of `src/cuda/glm_dsa.cu`.
#[repr(C)]
struct Args {
    dst: *mut c_void,
    ne: [i64; 4],
    nb: [i64; 4],
    src: [*const c_void; 2],
    src_ne: [[i64; 4]; 2],
    src_nb: [[i64; 4]; 2],
}

/// `dim3`.
#[repr(C)]
struct Dim3 {
    x: u32,
    y: u32,
    z: u32,
}

unsafe extern "C" {
    /// The kernels as the CUDA runtime knows them (their host stubs' addresses).
    static legion_glm_dsa_kernels: [*const c_void; 1];
    fn cudaLaunchKernel(
        func: *const c_void,
        grid: Dim3,
        block: Dim3,
        args: *mut *mut c_void,
        shared: usize,
        stream: *mut c_void,
    ) -> i32;
}

/// The kernel's threads (`ROWS_CAT_THREADS`).
const THREADS: u32 = 128;

/// [`super::rows_cat`]: a block per row (head, token).
pub(super) unsafe fn rows_cat(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    let rows = dst.ne[1] * dst.ne[2];
    if rows == 0 {
        return Ok(());
    }
    // SAFETY: a node of this op in device memory, its two sources set; the kernel reads `a`
    // from the launch's copy of its argument.
    unsafe {
        let (s0, s1) = (&*dst.src[0], &*dst.src[1]);
        let mut a = Args {
            dst: dst.data,
            ne: dst.ne,
            nb: dst.nb.map(|b| b as i64),
            src: [s0.data as *const c_void, s1.data as *const c_void],
            src_ne: [s0.ne, s1.ne],
            src_nb: [s0.nb.map(|b| b as i64), s1.nb.map(|b| b as i64)],
        };
        let mut argv = [(&raw mut a).cast::<c_void>()];
        let grid = Dim3 {
            x: dst.ne[1] as u32,
            y: dst.ne[2].min(65_535) as u32,
            z: 1,
        };
        let block = Dim3 {
            x: THREADS,
            y: 1,
            z: 1,
        };
        match cudaLaunchKernel(
            legion_glm_dsa_kernels[0],
            grid,
            block,
            argv.as_mut_ptr(),
            0,
            stream,
        ) {
            0 => Ok(()),
            e => Err(format!("glm_dsa_rows_cat: CUDA error {e}")),
        }
    }
}
