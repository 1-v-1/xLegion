// GLM-5's own op (src/model/glm_dsa/ops.rs, whose CPU reference defines it): MLA's absorbed
// query rows put together, each row of source 0 followed by the same row of source 1. Kernel
// bodies only: the Rust side (src/model/glm_dsa/ops/cuda.rs) launches it with
// cudaLaunchKernel, the node described generically (data, shape, byte strides) as in
// legion_glm_dsa_args. A copy: the CPU's bits.

#include <cstdint>

extern "C" {

struct legion_glm_dsa_args {
    void *       dst;
    int64_t      ne[4];
    int64_t      nb[4];
    const void * src[2];
    int64_t      src_ne[2][4];
    int64_t      src_nb[2][4];
};

}  // extern "C"

namespace {

using A = legion_glm_dsa_args;

// Row (head blockIdx.x, token blockIdx.y + k · gridDim.y) of the output: the row of source 0
// (F32 [da, h, n]) then the row of source 1 (F32 [db, h, n]); rows contiguous, any strides.
__global__ void rows_cat_kernel(const A a) {
    const int64_t da = a.src_ne[0][0], db = a.src_ne[1][0];
    const int64_t hd = blockIdx.x;
    for (int64_t t = blockIdx.y; t < a.ne[2]; t += gridDim.y) {
        const float * x = (const float *) ((const char *) a.src[0] + hd * a.src_nb[0][1] + t * a.src_nb[0][2]);
        const float * y = (const float *) ((const char *) a.src[1] + hd * a.src_nb[1][1] + t * a.src_nb[1][2]);
        float *       o = (float *) ((char *) a.dst + hd * a.nb[1] + t * a.nb[2]);
        for (int64_t i = threadIdx.x; i < da + db; i += blockDim.x) {
            o[i] = i < da ? x[i] : y[i - da];
        }
    }
}

}  // namespace

extern "C" const void * const legion_glm_dsa_kernels[1] = {
    reinterpret_cast<const void *>(&rows_cat_kernel),
};
