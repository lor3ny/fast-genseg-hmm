// libtensorfb, CUDA backend: the tensor forward-backward of include/tensorfb.h on the GPU.
// Not written yet: tfb_estep returns TFB_NOT_IMPLEMENTED, so the Java ChromHMM runs its own kernel.
//
// Planned decomposition: Bricks in parallel over combinations and powers; the boundary values of the forward and
// backward chains by a parallel scan of the run matrices; then one work item per run (posteriors, expected
// transitions), reduced into gammaobservedsum and sxi. The host function copies the inputs to the device and the
// outputs back; it returns TFB_ERROR on any CUDA error.

#include "tensorfb.h"

extern "C" const char *tfb_backend(void)
{
    return "cuda";
}

extern "C" int tfb_estep(int32_t numtime, const int32_t *obs,
                         int32_t numruns, const int32_t *runcombo, const int32_t *runfirst, const int32_t *runlength,
                         int32_t numstates, int32_t numcombo,
                         const double *emissionproducts, const double *probinit, const double *transitionprobs,
                         double *gammaobservedsum, double *sxi, double *gamma0, double *gamma, double *loglike)
{
    (void) numtime; (void) obs; (void) numruns; (void) runcombo; (void) runfirst; (void) runlength;
    (void) numstates; (void) numcombo; (void) emissionproducts; (void) probinit; (void) transitionprobs;
    (void) gammaobservedsum; (void) sxi; (void) gamma0; (void) gamma; (void) loglike;

    // TODO: device buffers, Brick kernel, scan of the run boundaries, per-run kernel, reductions
    return TFB_NOT_IMPLEMENTED;
}
