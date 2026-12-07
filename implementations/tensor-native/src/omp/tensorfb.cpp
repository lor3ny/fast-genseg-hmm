// libtensorfb, OpenMP backend (C++, several threads inside each chromosome): the tensor forward-backward of
// include/tensorfb.h.
//
// The steps of src/common/kernel.hpp, with the threads of OpenMP (OMP_NUM_THREADS, default: one per core):
//   1. the Bricks (calling thread)
//   2. the forward chain and the backward chain of the run boundaries at the same time, on two threads (one with
//      OMP_NUM_THREADS=1): beta does not depend on alpha (as in 2p-tensor-java)
//   3. the runs, now independent, split over the threads in contiguous blocks of about the same number of bins; each
//      thread adds its posteriors and expected transitions to its own totals, which are then added to the running
//      totals in thread order
// The boundary values are those of tensor-java to the last digit; the sums over the bins are taken in another order
// (per block, then block by block), so the models match tensor-java up to rounding. They depend on the number of
// threads only through that order, and are the same from one run to the next with the same OMP_NUM_THREADS.
//
// ChromHMM's -p threads would each start their own OpenMP team: use this backend without -p, or with
// OMP_NUM_THREADS=1.

#include "tensorfb.h"
#include "../common/kernel.hpp"

#include <omp.h>

namespace
{
thread_local tfb::Shared shared;
thread_local tfb::RunBuffers buffers;   // the buffers of each OpenMP thread

/** The totals of one thread, added to the running totals at the end. */
struct Totals
{
    std::vector<double> gammaobservedsum, sxi;
};
}

extern "C" const char *tfb_backend(void)
{
    return "omp";
}

extern "C" int tfb_estep(int32_t numtime, const int32_t *obs,
                         int32_t numruns, const int32_t *runcombo, const int32_t *runfirst, const int32_t *runlength,
                         int32_t numstates, int32_t numcombo,
                         const double *emissionproducts, const double *probinit, const double *transitionprobs,
                         double *gammaobservedsum, double *sxi, double *gamma0, double *gamma, double *loglike)
{
    const tfb::Problem pb = {numtime, obs, numruns, runcombo, runfirst, runlength, numstates, numcombo,
                             emissionproducts, probinit, transitionprobs};
    const int32_t N = numstates;
    tfb::Shared &sh = shared;

    //* 1. Bricks
    tfb::buildBricks(pb, sh);

    //* 2. forward and backward chains of the run boundaries, at the same time
    double dloglike = 0;
    tfb::grow(sh.alphastart, ((std::size_t) numruns + 1) * N);
    tfb::grow(sh.betaend, (std::size_t) std::max(numruns, 1) * N);
    #pragma omp parallel sections num_threads(std::min(2, omp_get_max_threads()))
    {
        #pragma omp section
        dloglike = tfb::forwardChain(pb, sh);
        #pragma omp section
        tfb::backwardChain(pb, sh);
    }
    *loglike = dloglike;

    //* 3. the runs, in blocks of about the same number of bins, one block per thread
    const int nthreads = std::max(1, std::min(omp_get_max_threads(), (int) std::max(numruns, 1)));
    std::vector<int32_t> blockstart(nthreads + 1, numruns);
    blockstart[0] = 0;
    {
        // block b starts at the first run whose first bin reaches b / nthreads of the bins
        int nblock = 1;
        for (int32_t nrun = 0; (nrun < numruns) && (nblock < nthreads); nrun++)
        {
            while ((nblock < nthreads) && ((int64_t) runfirst[nrun] * nthreads >= (int64_t) nblock * numtime))
            {
                blockstart[nblock++] = nrun;
            }
        }
    }
    std::vector<Totals> totals(nthreads);

    #pragma omp parallel num_threads(nthreads)
    {
        const int nthread = omp_get_thread_num();
        Totals &mine = totals[nthread];
        double *mygammaobservedsum = nullptr, *mysxi = nullptr;
        if (gammaobservedsum != nullptr)
        {
            mine.gammaobservedsum.assign((std::size_t) numcombo * N, 0.0);
            mygammaobservedsum = mine.gammaobservedsum.data();
        }
        if (sxi != nullptr)
        {
            mine.sxi.assign((std::size_t) N * N, 0.0);
            mysxi = mine.sxi.data();
        }
        // the last block also has the last bin
        if (nthread == nthreads - 1)
        {
            tfb::lastBin(pb, sh, mygammaobservedsum, gamma0, gamma);
        }
        for (int32_t nrun = blockstart[nthread + 1] - 1; nrun >= blockstart[nthread]; nrun--)
        {
            tfb::doRun(nrun, pb, sh, buffers, mygammaobservedsum, mysxi, gamma0, gamma);
        }
    }

    // the totals of the threads, in thread order, added to the running totals
    for (int nthread = 0; nthread < nthreads; nthread++)
    {
        if (gammaobservedsum != nullptr)
        {
            for (std::size_t n = 0; n < (std::size_t) numcombo * N; n++)
            {
                gammaobservedsum[n] += totals[nthread].gammaobservedsum[n];
            }
        }
        if (sxi != nullptr)
        {
            for (std::size_t n = 0; n < (std::size_t) N * N; n++)
            {
                sxi[n] += totals[nthread].sxi[n];
            }
        }
    }
    return TFB_OK;
}
