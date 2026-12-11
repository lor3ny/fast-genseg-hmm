// libtensorfb, CUDA backend (cuBLAS): the tensor forward-backward of include/tensorfb.h on a GPU, with a pool of
// device streams and cuBLAS handles, one per concurrent call.
//
// Same decomposition as the BLAS backend (src/blas/tensorfb.cpp), and the same host part: the Bricks, the forward
// and backward chains of the run boundaries (src/common/kernel.hpp) and the counting sort of the runs by
// (combination, padded length) stay on the host. A batch of C runs of combination o, padded to length K, goes to the
// device, where
//   gather    Alpha (C x N) and Beta (C x N) from alphastart and betaend, by the sorted run order      one kernel
//   U  = Alpha . Forward_o (C x (K - 1) N, skipped when K = 1)                                         one GEMM
//   V  = Beta  . Backward_o (C x K N)                                                                  one GEMM
//   bins      one thread per bin: the posteriors into G (and into the caller's gamma), the Ut and Vt rows  one kernel
//   run sums  one thread per (run, state): runrest and runfirstgamma, at the run's own index            one kernel
//   S_o += Ut^T . Vt (N x N, only when the caller wants sxi)                                            one GEMM
// The arrays are row-major and cuBLAS is column-major, so every product is computed transposed, with the operands
// swapped and the row-major leading dimensions (C^T = B^T A^T). The Bricks are read on the device at offset
// poweroffset[o] * N with leading dimension nrowlength: the three GEMMs of a batch are the three GEMMs of doBatch.
// Per call the inputs go up through pinned staging buffers; the results come back in one download (runrest,
// runfirstgamma, S and gamma) followed by one cudaStreamSynchronize, and the totals are added on the host in run
// order. So the numbers do not depend on the batch sizes, nor on which thread ran which batch: the values of the
// BLAS backend to rounding.
//
// Concurrency (option (a) of ChromHMM's -p): the Java glue calls tfb_estep from several threads, and every call
// borrows a context from a process-wide pool, keeps it for the whole call and returns it at the end: one
// non-blocking stream, one cuBLAS handle (with its own 4 MiB workspace), its own device and pinned host buffers and
// its own copy of the host state of kernel.hpp, allocated on the first use of that context and only grown
// afterwards. A context is used by one call at a time, and the contexts are reused across calls and live until the
// process ends. The only lock is the one around borrowing and returning a context, never held during the
// computation: no default stream, no device-wide synchronisation, a call synchronises its own stream once, before
// reading the results back.

#include "tensorfb.h"
#include "../common/kernel.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace
{

/**
 * The values of U, V, Ut, Vt and G of one batch: 2^TFB_NBATCH_LOG2 doubles. The BLAS backend sizes a batch for the
 * cache of a core; here the batch is the unit of the GEMMs of the device, so it is sized for the GPU: 2^22 doubles
 * (32 MB per array) keeps even the shortest runs' products large. Compile with -DTFB_NBATCH_LOG2=k to change it.
 */
#ifndef TFB_NBATCH_LOG2
#define TFB_NBATCH_LOG2 22
#endif
constexpr std::size_t NBATCH = std::size_t(1) << TFB_NBATCH_LOG2;

/** Threads per block of every kernel: one thread per bin, or per (run, state). */
constexpr int32_t NBLOCK = 256;

/** The cuBLAS workspace of one context, one per handle. */
constexpr std::size_t NWORKSPACE = std::size_t(4) << 20;

/** A batch: runs order[nbegin..nend) of one combination, padded to length nlength. */
struct Batch
{
    int32_t ncombo, nlength, nbegin, nend;
};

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

/** The result of a CUDA or cuBLAS call: false is TFB_ERROR, checked at every call site. */
bool ok(cudaError_t err)
{
    return err == cudaSuccess;
}

bool ok(cublasStatus_t status)
{
    return status == CUBLAS_STATUS_SUCCESS;
}

/** A device array of the context: allocated on demand, freed when the context goes away. */
template <typename T>
struct DeviceBuffer
{
    T *ptr = nullptr;
    std::size_t ncap = 0;

    /** The array with room for n values (nullptr when the allocation fails). */
    T *ensure(std::size_t n)
    {
        if (ncap >= n)
        {
            return ptr;
        }
        release();
        if (n == 0)
        {
            return nullptr;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T)) != cudaSuccess)
        {
            ptr = nullptr;
            return nullptr;
        }
        ncap = n;
        return ptr;
    }

    void release()
    {
        if (ptr != nullptr)
        {
            cudaFree(ptr);
            ptr = nullptr;
        }
        ncap = 0;
    }
};

/** A pinned host array of the context, used as staging buffer of the asynchronous copies. */
template <typename T>
struct HostBuffer
{
    T *ptr = nullptr;
    std::size_t ncap = 0;

    /** The array with room for n values (nullptr when the allocation fails). */
    T *ensure(std::size_t n)
    {
        if (ncap >= n)
        {
            return ptr;
        }
        release();
        if (n == 0)
        {
            return nullptr;
        }
        if (cudaHostAlloc(reinterpret_cast<void **>(&ptr), n * sizeof(T), cudaHostAllocDefault) != cudaSuccess)
        {
            ptr = nullptr;
            return nullptr;
        }
        ncap = n;
        return ptr;
    }

    void release()
    {
        if (ptr != nullptr)
        {
            cudaFreeHost(ptr);
            ptr = nullptr;
        }
        ncap = 0;
    }
};

/** Everything one call owns while it runs: the stream, the handle and the buffers, all reused across calls. */
struct Context
{
    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
    void *workspace = nullptr;
    bool ready = false;

    // the call's inputs on the device
    DeviceBuffer<double> forward, backward, muinv, alphastart, betaend;
    DeviceBuffer<int32_t> order, runfirst, runlength;
    // one batch
    DeviceBuffer<double> alpha, beta, u, v, ut, vt, g;
    // the call's results on the device
    DeviceBuffer<double> runrest, runfirstgamma, s, gamma;
    // the staging buffers of the copies
    HostBuffer<double> hforward, hbackward, hmuinv, halphastart, hbetaend;
    HostBuffer<int32_t> horder, hrunfirst, hrunlength;
    HostBuffer<double> hrunrest, hrunfirstgamma, hs, hgamma;

    tfb::Shared shared;

    ~Context()
    {
        release();
    }

    /** The stream, the handle and its workspace, once per context. */
    bool create();

    /** Frees everything, ignoring the errors: the context may go away while the runtime shuts down. */
    void release();
};

/**
 * The contexts of the process, borrowed at the start of a call and returned at its end. The mutex is held only for
 * the borrow and the return, never during the computation, so concurrent calls still run in parallel, each on its own
 * context. The contexts are never destroyed while the process runs: they are reused by every call, and freeing them
 * at exit would call CUDA while the runtime shuts down.
 */
std::mutex g_contextMutex;
std::vector<Context *> g_contexts;

/** A context of the pool, borrowed for the scope and given back at its end. */
struct ContextGuard
{
    Context *context = nullptr;

    /** A context of the pool, or a new one when the pool is empty (nullptr when it cannot be created). */
    ContextGuard()
    {
        {
            std::lock_guard<std::mutex> lock(g_contextMutex);
            if (!g_contexts.empty())
            {
                context = g_contexts.back();
                g_contexts.pop_back();
                return;
            }
        }
        // no free context: a new one, created outside the lock
        Context *created = new Context;
        if (!created->create())
        {
            delete created;
            return;
        }
        context = created;
    }

    ~ContextGuard()
    {
        if (context != nullptr)
        {
            std::lock_guard<std::mutex> lock(g_contextMutex);
            g_contexts.push_back(context);
        }
    }
};

bool Context::create()
{
    if (!ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)))
    {
        release();
        return false;
    }
    if (!ok(cublasCreate(&handle)))
    {
        release();
        return false;
    }
    if (!ok(cublasSetStream(handle, stream)))
    {
        release();
        return false;
    }
    if (!ok(cudaMalloc(&workspace, NWORKSPACE)))
    {
        release();
        return false;
    }
    if (!ok(cublasSetWorkspace(handle, workspace, NWORKSPACE)))
    {
        release();
        return false;
    }
    ready = true;
    return true;
}

void Context::release()
{
    if (handle != nullptr)
    {
        cublasDestroy(handle);
        handle = nullptr;
    }
    if (stream != nullptr)
    {
        cudaStreamDestroy(stream);
        stream = nullptr;
    }
    if (workspace != nullptr)
    {
        cudaFree(workspace);
        workspace = nullptr;
    }
    forward.release();
    backward.release();
    muinv.release();
    alphastart.release();
    betaend.release();
    order.release();
    runfirst.release();
    runlength.release();
    alpha.release();
    beta.release();
    u.release();
    v.release();
    ut.release();
    vt.release();
    g.release();
    runrest.release();
    runfirstgamma.release();
    s.release();
    gamma.release();
    hforward.release();
    hbackward.release();
    hmuinv.release();
    halphastart.release();
    hbetaend.release();
    horder.release();
    hrunfirst.release();
    hrunlength.release();
    hrunrest.release();
    hrunfirstgamma.release();
    hs.release();
    hgamma.release();
    ready = false;
}

/**
 * Alpha (C x N) and Beta (C x N) of a batch: the boundary values of its runs, in the order of the batch.
 * order[0..C) holds the runs of the batch as indices into alphastart and betaend.
 */
__global__ void gatherKernel(const double *__restrict__ alphastart, const double *__restrict__ betaend,
                             const int32_t *__restrict__ order, int32_t C, int32_t N, double *__restrict__ alpha,
                             double *__restrict__ beta)
{
    const int32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= C * N)
    {
        return;
    }
    const int32_t c = n / N, ni = n - c * N;
    const int32_t nrun = order[c];
    alpha[n] = alphastart[(std::size_t) nrun * N + ni];
    beta[n] = betaend[(std::size_t) nrun * N + ni];
}

/**
 * The bins of a batch, one thread per (run c, bin nd < K). The bin nt = nfirst - 1 + nm with nm = nlength - 1 - nd
 * has alpha in the row block nm - 1 of U (nm = 0: the alpha before the run, in Alpha) and beta at nt + 1 in the row
 * block nd - 1 of V (nd = 0: the beta at the run's end, in Beta); from them the posteriors, the row of Ut = u /
 * (mu[d] * denominator) and the row of Vt = beta at the next bin. A bin with a vanishing denominator, and a bin past
 * the run's length (padding), contribute a zero row, which the GEMM of the expected transitions adds nothing for.
 */
__global__ void binsKernel(const double *__restrict__ alpha, const double *__restrict__ beta,
                           const double *__restrict__ u, const double *__restrict__ v,
                           const int32_t *__restrict__ order, const int32_t *__restrict__ runfirst,
                           const int32_t *__restrict__ runlength, const double *__restrict__ muinv,
                           int32_t nk, int32_t C, int32_t K, int32_t N, std::size_t nucols, std::size_t nvcols,
                           double *__restrict__ gamma, double *__restrict__ ut, double *__restrict__ vt,
                           double *__restrict__ g)
{
    const int32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= C * K)
    {
        return;
    }
    const int32_t c = n / K, nd = n - c * K;
    double *utrow = ut + (std::size_t) n * N;
    double *vtrow = vt + (std::size_t) n * N;
    double *grow_bin = g + (std::size_t) n * N;
    const int32_t nrun = order[c];
    const int32_t nfirst = runfirst[nrun], nlength = runlength[nrun];
    if (nd >= nlength)
    {
        for (int32_t ni = 0; ni < N; ni++)
        {
            utrow[ni] = 0;
            vtrow[ni] = 0;
        }
        return;
    }
    const int32_t nm = nlength - 1 - nd;
    const int32_t nt = nfirst - 1 + nm;
    const double *uu = (nm == 0) ? alpha + (std::size_t) c * N
                                 : u + (std::size_t) c * nucols + (std::size_t) (nm - 1) * N;
    const double *vv = v + (std::size_t) c * nvcols + (std::size_t) nd * N;
    const double *vnext = (nd == 0) ? beta + (std::size_t) c * N
                                    : v + (std::size_t) c * nvcols + (std::size_t) (nd - 1) * N;
    double ddenom = 0;
    for (int32_t ni = 0; ni < N; ni++)
    {
        ddenom += uu[ni] * vv[ni];
    }
    if (ddenom > 0)
    {
        const double dinv = 1.0 / ddenom;
        const double dscale = dinv * muinv[nk + nd];
        for (int32_t ni = 0; ni < N; ni++)
        {
            const double dgamma = uu[ni] * vv[ni] * dinv;
            grow_bin[ni] = dgamma;
            utrow[ni] = uu[ni] * dscale;
            vtrow[ni] = vnext[ni];
            if (gamma != nullptr)
            {
                gamma[(std::size_t) nt * N + ni] = dgamma;
            }
        }
    }
    else
    {
        for (int32_t ni = 0; ni < N; ni++)
        {
            grow_bin[ni] = 0;
            utrow[ni] = 0;
            vtrow[ni] = 0;
            if (gamma != nullptr)
            {
                gamma[(std::size_t) nt * N + ni] = 0;
            }
        }
    }
}

/**
 * The per-run totals of a batch, one thread per (run c, state ni): the posteriors of the bins with nm >= 1 added in
 * the fixed order nd = 0, 1, ... into runrest, and the posteriors of the bin with nm == 0 (bin nfirst - 1) copied into
 * runfirstgamma. Both at the run's own index: a run belongs to one batch only.
 */
__global__ void runSumKernel(const double *__restrict__ g, const int32_t *__restrict__ order,
                             const int32_t *__restrict__ runlength, int32_t C, int32_t K, int32_t N,
                             double *__restrict__ runrest, double *__restrict__ runfirstgamma)
{
    const std::size_t t = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t c = t / N, ni = t - c * N;
    if (c >= (std::size_t) C)
    {
        return;
    }
    const int32_t nrun = order[c];
    const int32_t nlength = runlength[nrun];
    const double *gbase = g + c * K * N;
    double sum = 0;
    for (int32_t nd = 0; nd < nlength - 1; nd++)
    {
        sum += gbase[(std::size_t) nd * N + ni];
    }
    double *rest = runrest + (std::size_t) nrun * N;
    rest[ni] = sum;
    double *firstout = runfirstgamma + (std::size_t) nrun * N;
    firstout[ni] = gbase[(std::size_t) (nlength - 1) * N + ni];
}

}  // namespace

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
    ContextGuard guard;
    if (guard.context == nullptr)
    {
        return TFB_ERROR;
    }
    Context &cx = *guard.context;

    const tfb::Problem pb = {numtime, obs, numruns, runcombo, runfirst, runlength, numstates, numcombo,
                             emissionproducts, probinit, transitionprobs};
    const int32_t N = numstates, NN = N * N;
    tfb::Shared &sh = cx.shared;
    cudaStream_t &stream = cx.stream;

    //* Bricks, then the forward and backward chains of the run boundaries (the host part of the BLAS backend)
    tfb::buildBricks(pb, sh);
    const double dloglike = tfb::forwardChain(pb, sh);
    tfb::backwardChain(pb, sh);
    if (loglike != nullptr)
    {
        *loglike = dloglike;
    }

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
    std::vector<int32_t> order((std::size_t) std::max(numruns, 0));
    {
        std::vector<int32_t> next(count.begin(), count.end() - 1);
        for (int32_t nrun = 0; nrun < numruns; nrun++)
        {
            order[next[bucketOf(nrun)]++] = nrun;
        }
    }
    std::vector<Batch> batches;
    for (int32_t ncombo = 0; ncombo < numcombo; ncombo++)
    {
        for (int32_t nbucket = 0; nbucket < nmaxbucket; nbucket++)
        {
            const int32_t nbegin = count[ncombo * nmaxbucket + nbucket];
            const int32_t nend = count[ncombo * nmaxbucket + nbucket + 1];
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

    //* the device buffers of the call, and the pinned staging buffers of its copies
    const std::size_t nrowlength = sh.nrowlength;
    const std::size_t nbrick = (std::size_t) N * nrowlength;
    const std::size_t nalphastart = ((std::size_t) numruns + 1) * N;
    const std::size_t nbetaend = (std::size_t) numruns * N;
    const std::size_t nnrun = (std::size_t) std::max(numruns, 0) * N;  // runrest, runfirstgamma
    std::size_t nbatchvalues = 1;                                      // u, v, ut, vt, g: one value at least
    for (std::size_t n = 0; n < batches.size(); n++)
    {
        const std::size_t C = (std::size_t) (batches[n].nend - batches[n].nbegin);
        nbatchvalues = std::max(nbatchvalues, C * batches[n].nlength * N);
    }
    const bool bsxi = (sxi != nullptr);
    const bool bgamma = (gamma != nullptr) && (numruns > 0);

    double *dforward = cx.forward.ensure(nbrick);
    double *dbackward = cx.backward.ensure(nbrick);
    double *dmuinv = cx.muinv.ensure((std::size_t) sh.npowers);
    double *dalphastart = cx.alphastart.ensure(nalphastart);
    double *dbetaend = cx.betaend.ensure(nbetaend);
    int32_t *dorder = cx.order.ensure((std::size_t) std::max(numruns, 0));
    int32_t *drunfirst = cx.runfirst.ensure((std::size_t) std::max(numruns, 0));
    int32_t *drunlength = cx.runlength.ensure((std::size_t) std::max(numruns, 0));
    double *dalpha = cx.alpha.ensure(nalphastart);
    double *dbeta = cx.beta.ensure(nalphastart);
    double *du = cx.u.ensure(nbatchvalues);
    double *dv = cx.v.ensure(nbatchvalues);
    double *dut = cx.ut.ensure(nbatchvalues);
    double *dvt = cx.vt.ensure(nbatchvalues);
    double *dg = cx.g.ensure(nbatchvalues);
    double *drunrest = cx.runrest.ensure(nnrun);
    double *drunfirstgamma = cx.runfirstgamma.ensure(nnrun);
    double *ds = cx.s.ensure(bsxi ? (std::size_t) numcombo * NN : 0);
    double *dgamma = cx.gamma.ensure(bgamma ? (std::size_t) numtime * N : 0);
    double *hforward = cx.hforward.ensure(nbrick);
    double *hbackward = cx.hbackward.ensure(nbrick);
    double *hmuinv = cx.hmuinv.ensure((std::size_t) sh.npowers);
    double *halphastart = cx.halphastart.ensure(nalphastart);
    double *hbetaend = cx.hbetaend.ensure(nbetaend);
    int32_t *horder = cx.horder.ensure((std::size_t) std::max(numruns, 0));
    int32_t *hrunfirst = cx.hrunfirst.ensure((std::size_t) std::max(numruns, 0));
    int32_t *hrunlength = cx.hrunlength.ensure((std::size_t) std::max(numruns, 0));
    double *hrunrest = cx.hrunrest.ensure(nnrun);
    double *hrunfirstgamma = cx.hrunfirstgamma.ensure(nnrun);
    double *hs = cx.hs.ensure(bsxi ? (std::size_t) numcombo * NN : 0);
    double *hgamma = cx.hgamma.ensure(bgamma ? (std::size_t) numtime * N : 0);

    if (((nbrick > 0) && ((dforward == nullptr) || (dbackward == nullptr) || (hforward == nullptr) ||
                          (hbackward == nullptr))) ||
        ((sh.npowers > 0) && ((dmuinv == nullptr) || (hmuinv == nullptr))) ||
        (dalphastart == nullptr) || (halphastart == nullptr) || (dalpha == nullptr) || (dbeta == nullptr) ||
        ((nbetaend > 0) && ((dbetaend == nullptr) || (hbetaend == nullptr))) ||
        ((numruns > 0) && ((dorder == nullptr) || (drunfirst == nullptr) || (drunlength == nullptr) ||
                           (horder == nullptr) || (hrunfirst == nullptr) || (hrunlength == nullptr) ||
                           (drunrest == nullptr) || (drunfirstgamma == nullptr) || (hrunrest == nullptr) ||
                           (hrunfirstgamma == nullptr))) ||
        (du == nullptr) || (dv == nullptr) || (dut == nullptr) || (dvt == nullptr) || (dg == nullptr) ||
        (bsxi && ((ds == nullptr) || (hs == nullptr))) || (bgamma && ((dgamma == nullptr) || (hgamma == nullptr))))
    {
        return TFB_ERROR;
    }

    //* the call's inputs to the device, through the pinned staging buffers of the context
    if (nbrick > 0)
    {
        std::memcpy(hforward, sh.forward.data(), nbrick * sizeof(double));
        std::memcpy(hbackward, sh.backward.data(), nbrick * sizeof(double));
        if (!ok(cudaMemcpyAsync(dforward, hforward, nbrick * sizeof(double), cudaMemcpyHostToDevice, stream)) ||
            !ok(cudaMemcpyAsync(dbackward, hbackward, nbrick * sizeof(double), cudaMemcpyHostToDevice, stream)))
        {
            return TFB_ERROR;
        }
    }
    if (sh.npowers > 0)
    {
        std::memcpy(hmuinv, sh.muinv.data(), (std::size_t) sh.npowers * sizeof(double));
        if (!ok(cudaMemcpyAsync(dmuinv, hmuinv, (std::size_t) sh.npowers * sizeof(double), cudaMemcpyHostToDevice,
                                stream)))
        {
            return TFB_ERROR;
        }
    }
    std::memcpy(halphastart, sh.alphastart.data(), nalphastart * sizeof(double));
    if (!ok(cudaMemcpyAsync(dalphastart, halphastart, nalphastart * sizeof(double), cudaMemcpyHostToDevice, stream)))
    {
        return TFB_ERROR;
    }
    if (nbetaend > 0)
    {
        std::memcpy(hbetaend, sh.betaend.data(), nbetaend * sizeof(double));
        if (!ok(cudaMemcpyAsync(dbetaend, hbetaend, nbetaend * sizeof(double), cudaMemcpyHostToDevice, stream)))
        {
            return TFB_ERROR;
        }
    }
    if (numruns > 0)
    {
        std::memcpy(horder, order.data(), (std::size_t) numruns * sizeof(int32_t));
        std::memcpy(hrunfirst, runfirst, (std::size_t) numruns * sizeof(int32_t));
        std::memcpy(hrunlength, runlength, (std::size_t) numruns * sizeof(int32_t));
        if (!ok(cudaMemcpyAsync(dorder, horder, (std::size_t) numruns * sizeof(int32_t), cudaMemcpyHostToDevice,
                                stream)) ||
            !ok(cudaMemcpyAsync(drunfirst, hrunfirst, (std::size_t) numruns * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream)) ||
            !ok(cudaMemcpyAsync(drunlength, hrunlength, (std::size_t) numruns * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream)))
        {
            return TFB_ERROR;
        }
    }
    if (bsxi && !ok(cudaMemsetAsync(ds, 0, (std::size_t) numcombo * NN * sizeof(double), stream)))
    {
        return TFB_ERROR;
    }

    //* the batches on the device
    const double dOne = 1.0, dZero = 0.0;
    for (std::size_t nbatchindex = 0; nbatchindex < batches.size(); nbatchindex++)
    {
        const Batch &batch = batches[nbatchindex];
        const int32_t ncombo = batch.ncombo, K = batch.nlength, C = batch.nend - batch.nbegin;
        const int32_t nk = sh.poweroffset[ncombo];
        const std::size_t nucols = (std::size_t) (K - 1) * N, nvcols = (std::size_t) K * N;
        const int32_t nbins = C * K, nthreads = C * N;

        gatherKernel<<<(nthreads + NBLOCK - 1) / NBLOCK, NBLOCK, 0, stream>>>(dalphastart, dbetaend,
                                                                             dorder + batch.nbegin, C, N, dalpha,
                                                                             dbeta);
        if (!ok(cudaGetLastError()))
        {
            return TFB_ERROR;
        }
        // U^T = Forward_o^T . Alpha^T and V^T = Backward_o^T . Beta^T: the operands swapped, both arrays row-major
        if (nucols > 0)
        {
            if (!ok(cublasDgemm(cx.handle, CUBLAS_OP_N, CUBLAS_OP_N, (int) nucols, C, N, &dOne,
                                dforward + (std::size_t) nk * N, (int) nrowlength, dalpha, N, &dZero, du,
                                (int) nucols)))
            {
                return TFB_ERROR;
            }
        }
        if (!ok(cublasDgemm(cx.handle, CUBLAS_OP_N, CUBLAS_OP_N, (int) nvcols, C, N, &dOne,
                            dbackward + (std::size_t) nk * N, (int) nrowlength, dbeta, N, &dZero, dv, (int) nvcols)))
        {
            return TFB_ERROR;
        }
        binsKernel<<<(nbins + NBLOCK - 1) / NBLOCK, NBLOCK, 0, stream>>>(
            dalpha, dbeta, du, dv, dorder + batch.nbegin, drunfirst, drunlength, dmuinv, nk, C, K, N, nucols,
            nvcols, bgamma ? dgamma : nullptr, dut, dvt, dg);
        if (!ok(cudaGetLastError()))
        {
            return TFB_ERROR;
        }
        runSumKernel<<<((std::size_t) C * N + NBLOCK - 1) / NBLOCK, NBLOCK, 0, stream>>>(
            dg, dorder + batch.nbegin, drunlength, C, K, N, drunrest, drunfirstgamma);
        if (!ok(cudaGetLastError()))
        {
            return TFB_ERROR;
        }
        // S^T = Vt^T . Ut, with Ut transposed: the memory then holds S = Ut^T . Vt in row-major order
        if (bsxi && !ok(cublasDgemm(cx.handle, CUBLAS_OP_N, CUBLAS_OP_T, N, N, (int) nbins, &dOne, dvt, N, dut, N,
                                    &dOne, ds + (std::size_t) ncombo * NN, N)))
        {
            return TFB_ERROR;
        }
    }

    //* one download and one synchronisation of the stream
    if (nnrun > 0)
    {
        if (!ok(cudaMemcpyAsync(hrunrest, drunrest, nnrun * sizeof(double), cudaMemcpyDeviceToHost, stream)) ||
            !ok(cudaMemcpyAsync(hrunfirstgamma, drunfirstgamma, nnrun * sizeof(double), cudaMemcpyDeviceToHost,
                                stream)))
        {
            return TFB_ERROR;
        }
    }
    if (bsxi && !ok(cudaMemcpyAsync(hs, ds, (std::size_t) numcombo * NN * sizeof(double), cudaMemcpyDeviceToHost,
                                    stream)))
    {
        return TFB_ERROR;
    }
    if (bgamma && !ok(cudaMemcpyAsync(hgamma, dgamma, (std::size_t) numtime * N * sizeof(double),
                                      cudaMemcpyDeviceToHost, stream)))
    {
        return TFB_ERROR;
    }
    if (!ok(cudaStreamSynchronize(stream)))
    {
        return TFB_ERROR;
    }

    //* the totals on the host: gamma (the runs' bins, then the last bin), the sums per combination, sxi
    if (bgamma)
    {
        std::memcpy(gamma, hgamma, (std::size_t) numtime * N * sizeof(double));
    }
    tfb::lastBin(pb, sh, gammaobservedsum, gamma0, gamma);
    for (int32_t nrun = 0; nrun < numruns; nrun++)
    {
        if (gammaobservedsum != nullptr)
        {
            // every bin of the run has obs = runcombo[nrun] but the bin before it (nfirst - 1), which is the last bin
            // of the previous run and has its own combination
            const double *first = hrunfirstgamma + (std::size_t) nrun * N;
            const double *rest = hrunrest + (std::size_t) nrun * N;
            double *gos_first = gammaobservedsum + (std::size_t) obs[runfirst[nrun] - 1] * N;
            double *gos_rest = gammaobservedsum + (std::size_t) runcombo[nrun] * N;
            for (int32_t ni = 0; ni < N; ni++)
            {
                gos_first[ni] += first[ni];
            }
            for (int32_t ni = 0; ni < N; ni++)
            {
                gos_rest[ni] += rest[ni];
            }
        }
    }
    if ((gamma0 != nullptr) && (numruns > 0))
    {
        // bin 0 is the last bin of run 0, the only run that starts there
        std::memcpy(gamma0, hrunfirstgamma, (std::size_t) N * sizeof(double));
    }
    if (bsxi)
    {
        for (int32_t ncombo = 0; ncombo < numcombo; ncombo++)
        {
            const double *emissionproducts_ncombo = emissionproducts + (std::size_t) ncombo * N;
            const double *s_ncombo = hs + (std::size_t) ncombo * NN;
            for (int32_t ni = 0; ni < N; ni++)
            {
                for (int32_t nj = 0; nj < N; nj++)
                {
                    sxi[ni * N + nj] +=
                        transitionprobs[ni * N + nj] * s_ncombo[ni * N + nj] * emissionproducts_ncombo[nj];
                }
            }
        }
    }
    return TFB_OK;
}
