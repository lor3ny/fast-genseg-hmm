// libtensorfb, BLAS backend (C++, CBLAS, OpenMP threads): the tensor forward-backward of include/tensorfb.h with the
// work inside the runs done as matrix products (GEMM).
//
// After the forward and backward chains of the run boundaries (src/common/kernel.hpp, at the same time on two
// threads, one with OMP_NUM_THREADS=1), every run is independent, and all the runs of one combination o use the same Bricks. So the runs are
// grouped by combination and by length (lengths up to 1, 2, 4, ..., 256: a group of length K pads its runs to at most
// twice their length), each group is cut into batches of about NBATCH values, and for a batch of C runs:
//   U  = Alpha (C x N) . Forward_o (N x (K - 1) N)    alpha inside the runs: u[d + 1] = u[0] P[d]       one GEMM
//   V  = Beta  (C x N) . Backward_o (N x K N)         beta inside the runs:  v[d + 1] = P[d] v[0]       one GEMM
//   then, bin by bin, the posteriors (from U and V) and the rows of the expected transitions:
//   Ut[t] = u at bin t / (mu[d] * denominator at t),  Vt[t] = beta at bin t + 1
//   S_o += Ut^T . Vt                                  sum over the batch's bins of outer(u, v)          one GEMM
// and at the end sxi += A * S_o * b_o for every combination (A and b_o applied once per combination, not per run).
// Forward_o and Backward_o are the Bricks of o in the layouts of the Java kernel: forward[i][k * N + j] =
// backward[j][k * N + i] = P[k][i][j], i.e. N x (powers * N) matrices with leading dimension nrowlength. Each Brick
// is read once per batch instead of once per run, and the products run in the BLAS library's kernels.
//
// The batches are spread over the OpenMP threads (OMP_NUM_THREADS, dynamic schedule; each thread calls the BLAS
// library on one thread: link a single-threaded BLAS). Each batch adds to its own small totals, which are added up in
// batch order at the end: the results do not depend on which thread ran which batch, nor on the number of threads.
// The sums are taken in another order than in the Java kernel, so the models match tensor-java up to rounding. Any
// CBLAS works (OpenBLAS, BLIS, MKL; see the Makefile).

#include "tensorfb.h"
#include "../common/kernel.hpp"

#include <cblas.h>
#include <omp.h>

namespace
{

/**
 * The values of U (and of V) in one batch: 2^TFB_NBATCH_LOG2 doubles. 2^13 = 64 KB, so that U, V, Ut and Vt of a
 * batch (256 KB) stay in the L2 cache of a core: measured over the whole genome on the Zen 5 cores of the development
 * machine, 1 MB batches (2^17) were 25% slower on one thread and twice as slow on four (the four threads' batches
 * spilled into the shared L3); 32 KB to 256 KB were within 8% of 64 KB. Compile with -DTFB_NBATCH_LOG2=k to change it.
 */
#ifndef TFB_NBATCH_LOG2
#define TFB_NBATCH_LOG2 13
#endif
constexpr std::size_t NBATCH = std::size_t(1) << TFB_NBATCH_LOG2;

thread_local tfb::Shared shared;

/** A batch: runs order[nbegin..nend) of one combination, padded to length nlength. */
struct Batch
{
    int32_t ncombo, nlength, nbegin, nend;
};

/** The buffers of one thread. */
struct ThreadWork
{
    std::vector<double> alpha, beta, u, v, ut, vt;
};
thread_local ThreadWork threadwork;

/** The batches of one call, the runs sorted by combination and length, and the totals of each batch (numcombo x N
 *  posterior sums, then N x N expected transitions). Of the calling thread: passed by reference to the OpenMP threads,
 *  which have their own thread_local copies. */
thread_local std::vector<int32_t> callorder;
thread_local std::vector<Batch> callbatches;
thread_local std::vector<double> calltotals;

/** The smallest power of two >= n, at most nmax. */
int32_t paddedLength(int32_t n, int32_t nmax)
{
    int32_t npadded = 1;
    while (npadded < n)
    {
        npadded *= 2;
    }
    return std::min(npadded, nmax);
}

/** One batch: the two Brick GEMMs, the posteriors bin by bin, the GEMM of the expected transitions. */
void doBatch(const Batch &batch, const std::vector<int32_t> &order, const tfb::Problem &pb, const tfb::Shared &sh,
             ThreadWork &tw, double *mygammaobservedsum, double *mys, double *gamma0, double *gamma, bool bsxi,
             bool bgammasum)
{
    const int32_t N = pb.numstates;
    const int32_t nk = sh.poweroffset[batch.ncombo];
    const int32_t K = batch.nlength;
    const int32_t C = batch.nend - batch.nbegin;
    const std::size_t nucols = (std::size_t) (K - 1) * N, nvcols = (std::size_t) K * N;
    double *alpha = tfb::grow(tw.alpha, (std::size_t) C * N);
    double *beta = tfb::grow(tw.beta, (std::size_t) C * N);
    double *u = tfb::grow(tw.u, std::max<std::size_t>(C * nucols, 1));
    double *v = tfb::grow(tw.v, C * nvcols);
    double *ut = tfb::grow(tw.ut, C * nvcols);
    double *vt = tfb::grow(tw.vt, C * nvcols);

    for (int32_t c = 0; c < C; c++)
    {
        const int32_t nrun = order[batch.nbegin + c];
        std::memcpy(alpha + (std::size_t) c * N, sh.alphastart.data() + (std::size_t) nrun * N, N * sizeof(double));
        std::memcpy(beta + (std::size_t) c * N, sh.betaend.data() + (std::size_t) nrun * N, N * sizeof(double));
    }
    // U = Alpha . Forward_o (powers 0..K-2), V = Beta . Backward_o (powers 0..K-1)
    if (K > 1)
    {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C, (int) nucols, N, 1.0, alpha, N,
                    sh.forward.data() + (std::size_t) nk * N, (int) sh.nrowlength, 0.0, u, (int) nucols);
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C, (int) nvcols, N, 1.0, beta, N,
                sh.backward.data() + (std::size_t) nk * N, (int) sh.nrowlength, 0.0, v, (int) nvcols);

    // the bins: bin nt = nlast - d of a run of length L: alpha ~ u[L - 1 - d] (u[0] = alpha before the run, u[m] =
    // row block m - 1 of U), beta ~ v[d + 1] (row block d of V), beta at nt + 1 ~ v[d] (v[0] = beta at the run's end)
    std::size_t nrows = 0;
    for (int32_t c = 0; c < C; c++)
    {
        const int32_t nrun = order[batch.nbegin + c];
        const int32_t nfirst = pb.runfirst[nrun], nlength = pb.runlength[nrun];
        const double *urun = u + (std::size_t) c * nucols, *vrun = v + (std::size_t) c * nvcols;
        for (int32_t nd = 0; nd < nlength; nd++)
        {
            const int32_t nm = nlength - 1 - nd;
            const int32_t nt = nfirst - 1 + nm;
            const double *uu = (nm == 0) ? alpha + (std::size_t) c * N : urun + (std::size_t) (nm - 1) * N;
            const double *vv = vrun + (std::size_t) nd * N;
            const double *vnext = (nd == 0) ? beta + (std::size_t) c * N : vrun + (std::size_t) (nd - 1) * N;
            double ddenom = 0;
            for (int32_t ni = 0; ni < N; ni++)
            {
                ddenom += uu[ni] * vv[ni];
            }
            if (ddenom > 0)
            {
                const double dinv = 1.0 / ddenom;
                double *gammaobservedsum_nt = bgammasum ? mygammaobservedsum + (std::size_t) pb.obs[nt] * N : nullptr;
                double *gamma_nt = (gamma == nullptr) ? nullptr : gamma + (std::size_t) nt * N;
                for (int32_t ni = 0; ni < N; ni++)
                {
                    const double dgamma = uu[ni] * vv[ni] * dinv;
                    if (gammaobservedsum_nt != nullptr)
                    {
                        gammaobservedsum_nt[ni] += dgamma;
                    }
                    if (gamma_nt != nullptr)
                    {
                        gamma_nt[ni] = dgamma;
                    }
                }
                if ((nt == 0) && (gamma0 != nullptr))
                {
                    for (int32_t ni = 0; ni < N; ni++)
                    {
                        gamma0[ni] = uu[ni] * vv[ni] * dinv;
                    }
                }
                if (bsxi)
                {
                    const double dscale = dinv * sh.muinv[nk + nd];
                    double *utrow = ut + nrows * N;
                    double *vtrow = vt + nrows * N;
                    for (int32_t ni = 0; ni < N; ni++)
                    {
                        utrow[ni] = uu[ni] * dscale;
                        vtrow[ni] = vnext[ni];
                    }
                    nrows++;
                }
            }
            else
            {
                for (int32_t ni = 0; ni < N; ni++)
                {
                    tfb::store(0.0, nt, ni, pb, nullptr, gamma0, gamma);
                }
            }
        }
    }
    // S_o += Ut^T . Vt
    if (bsxi && (nrows > 0))
    {
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, N, N, (int) nrows, 1.0, ut, N, vt, N, 1.0, mys, N);
    }
}

}  // namespace

extern "C" const char *tfb_backend(void)
{
    return "blas";
}

extern "C" int tfb_estep(int32_t numtime, const int32_t *obs,
                         int32_t numruns, const int32_t *runcombo, const int32_t *runfirst, const int32_t *runlength,
                         int32_t numstates, int32_t numcombo,
                         const double *emissionproducts, const double *probinit, const double *transitionprobs,
                         double *gammaobservedsum, double *sxi, double *gamma0, double *gamma, double *loglike)
{
    const tfb::Problem pb = {numtime, obs, numruns, runcombo, runfirst, runlength, numstates, numcombo,
                             emissionproducts, probinit, transitionprobs};
    const int32_t N = numstates, NN = N * N;
    tfb::Shared &sh = shared;
    std::vector<int32_t> &order = callorder;
    std::vector<Batch> &batches = callbatches;

    //* Bricks, then the forward and backward chains of the run boundaries at the same time
    tfb::buildBricks(pb, sh);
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

    //* the runs sorted by combination and padded length (counting sort), cut into batches
    const int32_t nmaxbucket = 32;                      // padded lengths 2^0 .. 2^31
    std::vector<int32_t> count((std::size_t) numcombo * nmaxbucket + 1, 0);
    auto bucketOf = [&](int32_t nrun)
    {
        int32_t npadded = paddedLength(runlength[nrun], sh.nmaxpower[runcombo[nrun]]);
        int32_t nbucket = 0;
        while ((1 << nbucket) < npadded)
        {
            nbucket++;
        }
        return runcombo[nrun] * nmaxbucket + nbucket;
    };
    for (int32_t nrun = 0; nrun < numruns; nrun++)
    {
        count[bucketOf(nrun) + 1]++;
    }
    for (std::size_t n = 1; n < count.size(); n++)
    {
        count[n] += count[n - 1];
    }
    order.resize(numruns);
    {
        std::vector<int32_t> next(count.begin(), count.end() - 1);
        for (int32_t nrun = 0; nrun < numruns; nrun++)
        {
            order[next[bucketOf(nrun)]++] = nrun;
        }
    }
    batches.clear();
    for (int32_t ncombo = 0; ncombo < numcombo; ncombo++)
    {
        for (int32_t nbucket = 0; nbucket < nmaxbucket; nbucket++)
        {
            const int32_t nbegin = count[ncombo * nmaxbucket + nbucket], nend = count[ncombo * nmaxbucket + nbucket + 1];
            if (nbegin == nend)
            {
                continue;
            }
            const int32_t nlength = paddedLength(1 << nbucket, sh.nmaxpower[ncombo]);
            const int32_t nper = (int32_t) std::max<std::size_t>(1, NBATCH / ((std::size_t) nlength * N));
            for (int32_t n = nbegin; n < nend; n += nper)
            {
                batches.push_back({ncombo, nlength, n, std::min(nend, n + nper)});
            }
        }
    }

    //* the batches over the threads, each batch with its own totals
    const int32_t nbatches = (int32_t) batches.size();
    const int nthreads = std::max(1, std::min(omp_get_max_threads(), (int) nbatches));
    const std::size_t nslot = (std::size_t) numcombo * N + NN;
    std::vector<double> &totals = calltotals;
    totals.assign(nslot * nbatches, 0.0);
    const bool bsxi = (sxi != nullptr), bgammasum = (gammaobservedsum != nullptr);
    #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
    for (int32_t nbatch = 0; nbatch < nbatches; nbatch++)
    {
        double *slot = totals.data() + nslot * nbatch;
        doBatch(batches[nbatch], order, pb, sh, threadwork, slot, slot + (std::size_t) numcombo * N, gamma0, gamma,
                bsxi, bgammasum);
    }

    //* the totals: the last bin, then the batches in batch order; sxi += A * S_o * b_o per combination
    tfb::lastBin(pb, sh, gammaobservedsum, gamma0, gamma);
    std::vector<double> s((std::size_t) numcombo * NN, 0.0);
    for (int32_t nbatch = 0; nbatch < nbatches; nbatch++)
    {
        const double *slot = totals.data() + nslot * nbatch;
        if (bgammasum)
        {
            for (std::size_t n = 0; n < (std::size_t) numcombo * N; n++)
            {
                gammaobservedsum[n] += slot[n];
            }
        }
        double *s_ncombo = s.data() + (std::size_t) batches[nbatch].ncombo * NN;
        for (int32_t n = 0; n < NN; n++)
        {
            s_ncombo[n] += slot[(std::size_t) numcombo * N + n];
        }
    }
    if (bsxi)
    {
        for (int32_t ncombo = 0; ncombo < numcombo; ncombo++)
        {
            const double *emissionproducts_ncombo = emissionproducts + (std::size_t) ncombo * N;
            const double *s_ncombo = s.data() + (std::size_t) ncombo * NN;
            for (int32_t ni = 0; ni < N; ni++)
            {
                for (int32_t nj = 0; nj < N; nj++)
                {
                    sxi[ni * N + nj] += transitionprobs[ni * N + nj] * s_ncombo[ni * N + nj] * emissionproducts_ncombo[nj];
                }
            }
        }
    }
    return TFB_OK;
}
