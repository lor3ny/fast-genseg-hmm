// libtensorfb, CPU backend (C++, one thread): the tensor forward-backward of include/tensorfb.h.
//
// TensorForwardBackward.estep of implementations/tensor-java, operation for operation (src/common/kernel.hpp): the
// Bricks, the forward chain over the runs, the backward chain of the run boundaries, then the runs from last to
// first, adding to the running totals in the order of the Java kernel. The models are those of tensor-java to the
// last digit. Buffers are kept per thread (thread_local), so the -p threads of ChromHMM each have their own.

#include "tensorfb.h"
#include "../common/kernel.hpp"

namespace
{
thread_local tfb::Shared shared;
thread_local tfb::RunBuffers buffers;
}

extern "C" const char *tfb_backend(void)
{
    return "cpu";
}

extern "C" int tfb_estep(int32_t numtime, const int32_t *obs,
                         int32_t numruns, const int32_t *runcombo, const int32_t *runfirst, const int32_t *runlength,
                         int32_t numstates, int32_t numcombo,
                         const double *emissionproducts, const double *probinit, const double *transitionprobs,
                         double *gammaobservedsum, double *sxi, double *gamma0, double *gamma, double *loglike)
{
    const tfb::Problem pb = {numtime, obs, numruns, runcombo, runfirst, runlength, numstates, numcombo,
                             emissionproducts, probinit, transitionprobs};
    tfb::buildBricks(pb, shared);
    *loglike = tfb::forwardChain(pb, shared);
    tfb::backwardChain(pb, shared);
    tfb::lastBin(pb, shared, gammaobservedsum, gamma0, gamma);
    for (int32_t nrun = numruns - 1; nrun >= 0; nrun--)
    {
        tfb::doRun(nrun, pb, shared, buffers, gammaobservedsum, sxi, gamma0, gamma);
    }
    return TFB_OK;
}
