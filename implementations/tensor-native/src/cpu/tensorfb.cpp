// libtensorfb, CPU backend (C++): the tensor forward-backward of include/tensorfb.h.
//
// A port of TensorForwardBackward.estep of implementations/tensor-java, operation for operation, so that the results
// are those of tensor-java (and of tensor-numba). See that file for the method:
//   Brick[o][d] = M[o]^(d+1) / scale, M[o] = A diag(b_o), built once per call for the combinations that have runs
//   forward pass   alpha only at the run boundaries, one vector-matrix product per run
//   backward pass  alpha and beta inside each run with two Brick updates, then the posteriors, their sums per
//                  combination and the expected transitions of the run's bins
// The arrays are flat, as in the Java kernel: forward[i][k * N + j] = backward[j][k * N + i] = P[k][i][j], so that
// every Brick update is N axpy loops over K * N contiguous values. Unlike HotSpot, GCC vectorises those loops and the
// N x N update of the expected transitions (-O3 -march=native); -ffp-contract=off keeps the arithmetic of Java (no
// fused multiply-add). Buffers are kept per thread (thread_local) from one call to the next, so the -p threads of
// ChromHMM each have their own.

#include "tensorfb.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

namespace
{

/** Buffers kept by one thread from one call to the next (the Work of the Java kernel). */
struct Work
{
    std::vector<int32_t> nmaxpower, poweroffset;
    std::vector<double> forward, backward, lognorm, muinv, alphastart, u, v, m, p, q, srun;
};

thread_local Work work;

template <typename T>
T *grow(std::vector<T> &array, std::size_t nsize)
{
    if (array.size() < nsize)
    {
        array.resize(nsize);
    }
    return array.data();
}

/** The posterior of state ns at bin nt: added to its combination's sum, kept for bin 0, written to gamma. */
inline void store(double dgamma, int32_t nt, int32_t ns, int32_t numstates, const int32_t *obs,
                  double *gammaobservedsum, double *gamma0, double *gamma)
{
    if (gammaobservedsum != nullptr)
    {
        gammaobservedsum[(std::size_t) obs[nt] * numstates + ns] += dgamma;
    }
    if ((nt == 0) && (gamma0 != nullptr))
    {
        gamma0[ns] = dgamma;
    }
    if (gamma != nullptr)
    {
        gamma[(std::size_t) nt * numstates + ns] = dgamma;
    }
}

}  // namespace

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
    const int32_t N = numstates;
    const int32_t NN = N * N;

    //* Brick construction, for the combinations that have runs, up to the longest run of each
    int32_t *nmaxpower = grow(work.nmaxpower, numcombo);
    int32_t *poweroffset = grow(work.poweroffset, numcombo);
    std::fill(nmaxpower, nmaxpower + numcombo, 0);
    int32_t nmaxlength = 0;
    for (int32_t nrun = 0; nrun < numruns; nrun++)
    {
        nmaxpower[runcombo[nrun]] = std::max(nmaxpower[runcombo[nrun]], runlength[nrun]);
        nmaxlength = std::max(nmaxlength, runlength[nrun]);
    }
    int32_t npowers = 0;
    for (int32_t ncombo = 0; ncombo < numcombo; ncombo++)
    {
        poweroffset[ncombo] = npowers;
        npowers += nmaxpower[ncombo];
    }
    const std::size_t nrowlength = (std::size_t) npowers * N;
    double *__restrict forward = grow(work.forward, N * nrowlength);
    double *__restrict backward = grow(work.backward, N * nrowlength);
    double *__restrict lognorm = grow(work.lognorm, npowers);
    double *__restrict muinv = grow(work.muinv, npowers);
    double *__restrict m = grow(work.m, NN);
    double *__restrict p = grow(work.p, NN);
    double *__restrict q = grow(work.q, NN);

    for (int32_t ncombo = 0; ncombo < numcombo; ncombo++)
    {
        if (nmaxpower[ncombo] == 0)
        {
            continue;
        }
        const double *emissionproducts_ncombo = emissionproducts + (std::size_t) ncombo * N;
        for (int32_t ni = 0; ni < N; ni++)
        {
            for (int32_t nj = 0; nj < N; nj++)
            {
                m[ni * N + nj] = transitionprobs[ni * N + nj] * emissionproducts_ncombo[nj];
            }
        }
        for (int32_t nd = 0; nd < nmaxpower[ncombo]; nd++)
        {
            const int32_t nk = poweroffset[ncombo] + nd;
            // q = P[d - 1] M, and q = M for d = 0
            if (nd == 0)
            {
                std::memcpy(q, m, NN * sizeof(double));
            }
            else
            {
                for (int32_t ni = 0; ni < N; ni++)
                {
                    for (int32_t nj = 0; nj < N; nj++)
                    {
                        double dsum = 0;
                        for (int32_t nl = 0; nl < N; nl++)
                        {
                            dsum += p[ni * N + nl] * m[nl * N + nj];
                        }
                        q[ni * N + nj] = dsum;
                    }
                }
            }
            double dmax = q[0];
            for (int32_t nij = 1; nij < NN; nij++)
            {
                dmax = std::max(dmax, q[nij]);
            }
            muinv[nk] = 1.0 / dmax;
            lognorm[nk] = std::log(dmax) + ((nd > 0) ? lognorm[nk - 1] : 0.0);
            for (int32_t ni = 0; ni < N; ni++)
            {
                for (int32_t nj = 0; nj < N; nj++)
                {
                    const double dval = q[ni * N + nj] / dmax;
                    p[ni * N + nj] = dval;
                    forward[ni * nrowlength + (std::size_t) nk * N + nj] = dval;
                    backward[nj * nrowlength + (std::size_t) nk * N + ni] = dval;
                }
            }
        }
    }

    //* Forward pass over the runs: alphastart[r] = alpha at the bin before run r, alphastart[R] = alpha at the last
    //* bin, each summing to 1
    double *__restrict alphastart = grow(work.alphastart, ((std::size_t) numruns + 1) * N);
    const double *emissionproducts_first = emissionproducts + (std::size_t) obs[0] * N;
    double dsum = 0;
    for (int32_t nj = 0; nj < N; nj++)
    {
        alphastart[nj] = probinit[nj] * emissionproducts_first[nj];
        dsum += alphastart[nj];
    }
    for (int32_t nj = 0; nj < N; nj++)
    {
        alphastart[nj] /= dsum;
    }
    double dloglike = std::log(dsum);

    for (int32_t nrun = 0; nrun < numruns; nrun++)
    {
        // alpha at the last bin of the run = alpha before the run times P[K - 1], the run's last power
        const std::size_t nk = (std::size_t) poweroffset[runcombo[nrun]] + runlength[nrun] - 1;
        const std::size_t nin = (std::size_t) nrun * N, nout = nin + N;
        dsum = 0;
        for (int32_t nj = 0; nj < N; nj++)
        {
            double dval = 0;
            for (int32_t ni = 0; ni < N; ni++)
            {
                dval += alphastart[nin + ni] * forward[ni * nrowlength + nk * N + nj];
            }
            alphastart[nout + nj] = dval;
            dsum += dval;
        }
        for (int32_t nj = 0; nj < N; nj++)
        {
            alphastart[nout + nj] /= dsum;
        }
        dloglike += lognorm[nk] + std::log(dsum);
    }

    //* Backward pass over the runs, last to first
    double *__restrict u = grow(work.u, (std::size_t) std::max(nmaxlength, 1) * N);  // u[m] ~ alpha at bin nfirst - 1 + m
    double *__restrict v = grow(work.v, ((std::size_t) nmaxlength + 1) * N);         // v[0] = beta at nlast, v[d + 1] = P[d] v[0]
    double *__restrict srun = grow(work.srun, NN);

    // last bin: beta = 1/N, so the posterior is alpha
    int32_t nt = numtime - 1;
    for (int32_t nj = 0; nj < N; nj++)
    {
        v[nj] = 1.0 / N;
    }
    double ddenom = 0;
    for (int32_t ni = 0; ni < N; ni++)
    {
        ddenom += alphastart[(std::size_t) numruns * N + ni] * v[ni];
    }
    for (int32_t ni = 0; ni < N; ni++)
    {
        double dgamma = alphastart[(std::size_t) numruns * N + ni] * v[ni];
        if (ddenom > 0)
        {
            dgamma /= ddenom;
        }
        store(dgamma, nt, ni, N, obs, gammaobservedsum, gamma0, gamma);
    }

    for (int32_t nrun = numruns - 1; nrun >= 0; nrun--)
    {
        const int32_t ncombo = runcombo[nrun];
        const int32_t nk = poweroffset[ncombo];
        const int32_t nfirst = runfirst[nrun];
        const int32_t nlength = runlength[nrun];
        const int32_t nsize = nlength * N;
        const std::size_t nbase = (std::size_t) nk * N;

        // Brick update, sum over i: u[d + 1] = u[0] P[nk + d] for d < K - 1 (alpha at bins nfirst..nlast - 1)
        std::memcpy(u, alphastart + (std::size_t) nrun * N, N * sizeof(double));
        for (int32_t ni = 0; ni < N; ni++)
        {
            const double dalpha = u[ni];
            const double *__restrict row = forward + ni * nrowlength + nbase;
            double *__restrict out = u + N;
            if (ni == 0)
            {
                for (int32_t n = 0; n < nsize - N; n++)
                {
                    out[n] = dalpha * row[n];
                }
            }
            else
            {
                for (int32_t n = 0; n < nsize - N; n++)
                {
                    out[n] += dalpha * row[n];
                }
            }
        }
        // Brick update, sum over j: v[d + 1] = P[nk + d] v[0] for d < K (beta at bins nlast - 1..nfirst - 1)
        for (int32_t nj = 0; nj < N; nj++)
        {
            const double dbeta = v[nj];
            const double *__restrict row = backward + nj * nrowlength + nbase;
            double *__restrict out = v + N;
            if (nj == 0)
            {
                for (int32_t n = 0; n < nsize; n++)
                {
                    out[n] = dbeta * row[n];
                }
            }
            else
            {
                for (int32_t n = 0; n < nsize; n++)
                {
                    out[n] += dbeta * row[n];
                }
            }
        }

        // bin nt = nlast - 1 - d: alpha ~ u[K - 1 - d], beta ~ v[d + 1], beta at nt + 1 ~ v[d]
        if (sxi != nullptr)
        {
            std::fill(srun, srun + NN, 0.0);
        }
        for (int32_t nd = 0; nd < nlength; nd++)
        {
            const int32_t nm = nlength - 1 - nd;
            nt = nfirst - 1 + nm;
            const double *__restrict ut = u + (std::size_t) nm * N;
            const double *__restrict vt = v + (std::size_t) (nd + 1) * N;
            ddenom = 0;
            for (int32_t ni = 0; ni < N; ni++)
            {
                ddenom += ut[ni] * vt[ni];
            }
            if (ddenom > 0)
            {
                const double dinv = 1.0 / ddenom;
                double *gammaobservedsum_nt = (gammaobservedsum == nullptr) ? nullptr
                                              : gammaobservedsum + (std::size_t) obs[nt] * N;
                double *gamma_nt = (gamma == nullptr) ? nullptr : gamma + (std::size_t) nt * N;
                for (int32_t ni = 0; ni < N; ni++)
                {
                    const double dgamma = ut[ni] * vt[ni] * dinv;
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
                        gamma0[ni] = ut[ni] * vt[ni] * dinv;
                    }
                }
                if (sxi != nullptr)
                {
                    // xi[nt] = A * outer(u, b_o * v[d]) / (mu[d] * ddenom); A and b_o are applied once per run
                    const double dscale = dinv * muinv[nk + nd];
                    const double *__restrict vnext = v + (std::size_t) nd * N;
                    for (int32_t ni = 0; ni < N; ni++)
                    {
                        const double da = ut[ni] * dscale;
                        double *__restrict srow = srun + ni * N;
                        for (int32_t nj = 0; nj < N; nj++)
                        {
                            srow[nj] += da * vnext[nj];
                        }
                    }
                }
            }
            else
            {
                for (int32_t ni = 0; ni < N; ni++)
                {
                    store(0.0, nt, ni, N, obs, nullptr, gamma0, gamma);
                }
            }
        }
        if (sxi != nullptr)
        {
            const double *emissionproducts_ncombo = emissionproducts + (std::size_t) ncombo * N;
            for (int32_t ni = 0; ni < N; ni++)
            {
                for (int32_t nj = 0; nj < N; nj++)
                {
                    sxi[ni * N + nj] += transitionprobs[ni * N + nj] * srun[ni * N + nj] * emissionproducts_ncombo[nj];
                }
            }
        }

        // beta at bin nfirst - 1, scaled to sum 1, is beta at the last bin of the previous run
        dsum = 0;
        for (int32_t nj = 0; nj < N; nj++)
        {
            dsum += v[nsize + nj];
        }
        for (int32_t nj = 0; nj < N; nj++)
        {
            v[nj] = v[nsize + nj] / dsum;
        }
    }

    *loglike = dloglike;
    return TFB_OK;
}
