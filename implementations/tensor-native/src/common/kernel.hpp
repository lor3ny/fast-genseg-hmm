// The parts of the tensor forward-backward that every CPU backend of libtensorfb shares: a port of
// TensorForwardBackward.estep of implementations/tensor-java, operation for operation, cut into steps.
//
//   buildBricks         Brick[o][d] = M[o]^(d+1) / scale, M[o] = A diag(b_o), for the combinations that have runs
//   forwardChain        alpha at the run boundaries, one vector-matrix product per run, and the log-likelihood
//   backwardChain       beta at the run boundaries, one matrix-vector product per run: beta does not depend on alpha,
//                       so this chain can run at the same time as the forward one (as in 2p-tensor-java)
//   lastBin             the posterior of the last bin (beta = 1/N)
//   doRun               one run, given alpha before it and beta at its last bin: alpha and beta inside it with two
//                       Brick updates, then the posteriors, their sums per combination and the expected transitions
//
// After the two chains every run is independent: the backends differ only in how they go over the runs (one after
// the other, split over threads, or as matrix products). The arrays are flat, as in the Java kernel:
// forward[i][k * N + j] = backward[j][k * N + i] = P[k][i][j], so every Brick update is N axpy loops over K * N
// contiguous values, which GCC vectorises (-O3 -march=native). -ffp-contract=off keeps the arithmetic of Java (no
// fused multiply-add).

#ifndef TENSORFB_KERNEL_HPP
#define TENSORFB_KERNEL_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace tfb
{

template <typename T>
T *grow(std::vector<T> &array, std::size_t nsize)
{
    if (array.size() < nsize)
    {
        array.resize(nsize);
    }
    return array.data();
}

/** The problem of one call: the inputs of tfb_estep. */
struct Problem
{
    int32_t numtime;
    const int32_t *obs;
    int32_t numruns;
    const int32_t *runcombo, *runfirst, *runlength;
    int32_t numstates, numcombo;
    const double *emissionproducts, *probinit, *transitionprobs;
};

/** The Bricks and the boundary values of one call, built by the calling thread and read by all. */
struct Shared
{
    std::vector<int32_t> nmaxpower, poweroffset;
    std::vector<double> forward, backward, lognorm, muinv, alphastart, betaend, m, p, q;
    int32_t npowers = 0, nmaxlength = 0;
    std::size_t nrowlength = 0;
};

/** The buffers of the thread that goes over some runs. */
struct RunBuffers
{
    std::vector<double> u, v, srun;
};

/** The posterior of state ns at bin nt: added to its combination's sum, kept for bin 0, written to gamma. */
inline void store(double dgamma, int32_t nt, int32_t ns, const Problem &pb, double *gammaobservedsum, double *gamma0,
                  double *gamma)
{
    if (gammaobservedsum != nullptr)
    {
        gammaobservedsum[(std::size_t) pb.obs[nt] * pb.numstates + ns] += dgamma;
    }
    if ((nt == 0) && (gamma0 != nullptr))
    {
        gamma0[ns] = dgamma;
    }
    if (gamma != nullptr)
    {
        gamma[(std::size_t) nt * pb.numstates + ns] = dgamma;
    }
}

/** Brick construction, for the combinations that have runs, up to the longest run of each. */
inline void buildBricks(const Problem &pb, Shared &sh)
{
    const int32_t N = pb.numstates, NN = N * N;
    int32_t *nmaxpower = grow(sh.nmaxpower, pb.numcombo);
    int32_t *poweroffset = grow(sh.poweroffset, pb.numcombo);
    std::fill(nmaxpower, nmaxpower + pb.numcombo, 0);
    sh.nmaxlength = 0;
    for (int32_t nrun = 0; nrun < pb.numruns; nrun++)
    {
        nmaxpower[pb.runcombo[nrun]] = std::max(nmaxpower[pb.runcombo[nrun]], pb.runlength[nrun]);
        sh.nmaxlength = std::max(sh.nmaxlength, pb.runlength[nrun]);
    }
    int32_t npowers = 0;
    for (int32_t ncombo = 0; ncombo < pb.numcombo; ncombo++)
    {
        poweroffset[ncombo] = npowers;
        npowers += nmaxpower[ncombo];
    }
    sh.npowers = npowers;
    const std::size_t nrowlength = sh.nrowlength = (std::size_t) npowers * N;
    double *__restrict forward = grow(sh.forward, N * nrowlength);
    double *__restrict backward = grow(sh.backward, N * nrowlength);
    double *__restrict lognorm = grow(sh.lognorm, npowers);
    double *__restrict muinv = grow(sh.muinv, npowers);
    double *__restrict m = grow(sh.m, NN);
    double *__restrict p = grow(sh.p, NN);
    double *__restrict q = grow(sh.q, NN);

    for (int32_t ncombo = 0; ncombo < pb.numcombo; ncombo++)
    {
        if (nmaxpower[ncombo] == 0)
        {
            continue;
        }
        const double *emissionproducts_ncombo = pb.emissionproducts + (std::size_t) ncombo * N;
        for (int32_t ni = 0; ni < N; ni++)
        {
            for (int32_t nj = 0; nj < N; nj++)
            {
                m[ni * N + nj] = pb.transitionprobs[ni * N + nj] * emissionproducts_ncombo[nj];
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
}

/**
 * Forward pass over the runs: alphastart[r] = alpha at the bin before run r, alphastart[R] = alpha at the last bin,
 * each summing to 1. Returns the log-likelihood.
 */
inline double forwardChain(const Problem &pb, Shared &sh)
{
    const int32_t N = pb.numstates;
    const std::size_t nrowlength = sh.nrowlength;
    const double *__restrict forward = sh.forward.data();
    double *__restrict alphastart = grow(sh.alphastart, ((std::size_t) pb.numruns + 1) * N);
    const double *emissionproducts_first = pb.emissionproducts + (std::size_t) pb.obs[0] * N;
    double dsum = 0;
    for (int32_t nj = 0; nj < N; nj++)
    {
        alphastart[nj] = pb.probinit[nj] * emissionproducts_first[nj];
        dsum += alphastart[nj];
    }
    for (int32_t nj = 0; nj < N; nj++)
    {
        alphastart[nj] /= dsum;
    }
    double dloglike = std::log(dsum);

    for (int32_t nrun = 0; nrun < pb.numruns; nrun++)
    {
        // alpha at the last bin of the run = alpha before the run times P[K - 1], the run's last power
        const std::size_t nk = (std::size_t) sh.poweroffset[pb.runcombo[nrun]] + pb.runlength[nrun] - 1;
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
        dloglike += sh.lognorm[nk] + std::log(dsum);
    }
    return dloglike;
}

/**
 * Backward pass over the run boundaries: betaend[r] = beta at the last bin of run r, summing to 1; betaend[R - 1] =
 * 1/N. betaend[r - 1] = P[K_r - 1] betaend[r] scaled, the sums taken in the order of the Brick update of doRun, so
 * the values are those that the one-thread backward pass carries from run to run, to the last digit.
 */
inline void backwardChain(const Problem &pb, Shared &sh)
{
    const int32_t N = pb.numstates;
    const std::size_t nrowlength = sh.nrowlength;
    const double *__restrict backward = sh.backward.data();
    double *__restrict betaend = grow(sh.betaend, (std::size_t) std::max(pb.numruns, 1) * N);
    if (pb.numruns == 0)
    {
        return;
    }
    const std::size_t nlast = (std::size_t) (pb.numruns - 1) * N;
    for (int32_t nj = 0; nj < N; nj++)
    {
        betaend[nlast + nj] = 1.0 / N;
    }
    for (int32_t nrun = pb.numruns - 1; nrun > 0; nrun--)
    {
        const std::size_t nk = (std::size_t) sh.poweroffset[pb.runcombo[nrun]] + pb.runlength[nrun] - 1;
        const std::size_t nin = (std::size_t) nrun * N, nout = nin - N;
        double dsum = 0;
        for (int32_t ni = 0; ni < N; ni++)
        {
            double dval = 0;
            for (int32_t nj = 0; nj < N; nj++)
            {
                dval += betaend[nin + nj] * backward[nj * nrowlength + nk * N + ni];
            }
            betaend[nout + ni] = dval;
        }
        for (int32_t ni = 0; ni < N; ni++)
        {
            dsum += betaend[nout + ni];
        }
        for (int32_t ni = 0; ni < N; ni++)
        {
            betaend[nout + ni] /= dsum;
        }
    }
}

/** The last bin: beta = 1/N, so the posterior is alpha. */
inline void lastBin(const Problem &pb, const Shared &sh, double *gammaobservedsum, double *gamma0, double *gamma)
{
    const int32_t N = pb.numstates;
    const double *alphaend = sh.alphastart.data() + (std::size_t) pb.numruns * N;
    const double dbeta = 1.0 / N;
    double ddenom = 0;
    for (int32_t ni = 0; ni < N; ni++)
    {
        ddenom += alphaend[ni] * dbeta;
    }
    for (int32_t ni = 0; ni < N; ni++)
    {
        double dgamma = alphaend[ni] * dbeta;
        if (ddenom > 0)
        {
            dgamma /= ddenom;
        }
        store(dgamma, pb.numtime - 1, ni, pb, gammaobservedsum, gamma0, gamma);
    }
}

/**
 * Run nrun: adds the posteriors of its bins to gammaobservedsum and its expected transitions to sxi (both may be
 * null), writes gamma0 and gamma. The order of the operations is that of the Java kernel.
 */
inline void doRun(int32_t nrun, const Problem &pb, const Shared &sh, RunBuffers &rb, double *gammaobservedsum,
                  double *sxi, double *gamma0, double *gamma)
{
    const int32_t N = pb.numstates, NN = N * N;
    const std::size_t nrowlength = sh.nrowlength;
    const double *__restrict forward = sh.forward.data();
    const double *__restrict backward = sh.backward.data();
    double *__restrict u = grow(rb.u, (std::size_t) std::max(sh.nmaxlength, 1) * N);  // u[m] ~ alpha at nfirst - 1 + m
    double *__restrict v = grow(rb.v, ((std::size_t) sh.nmaxlength + 1) * N);         // v[d + 1] = P[d] v[0]
    double *__restrict srun = grow(rb.srun, NN);

    const int32_t ncombo = pb.runcombo[nrun];
    const int32_t nk = sh.poweroffset[ncombo];
    const int32_t nfirst = pb.runfirst[nrun];
    const int32_t nlength = pb.runlength[nrun];
    const int32_t nsize = nlength * N;
    const std::size_t nbase = (std::size_t) nk * N;

    std::memcpy(u, sh.alphastart.data() + (std::size_t) nrun * N, N * sizeof(double));
    std::memcpy(v, sh.betaend.data() + (std::size_t) nrun * N, N * sizeof(double));

    // Brick update, sum over i: u[d + 1] = u[0] P[nk + d] for d < K - 1 (alpha at bins nfirst..nlast - 1)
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
        const int32_t nt = nfirst - 1 + nm;
        const double *__restrict ut = u + (std::size_t) nm * N;
        const double *__restrict vt = v + (std::size_t) (nd + 1) * N;
        double ddenom = 0;
        for (int32_t ni = 0; ni < N; ni++)
        {
            ddenom += ut[ni] * vt[ni];
        }
        if (ddenom > 0)
        {
            const double dinv = 1.0 / ddenom;
            double *gammaobservedsum_nt = (gammaobservedsum == nullptr) ? nullptr
                                          : gammaobservedsum + (std::size_t) pb.obs[nt] * N;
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
                const double dscale = dinv * sh.muinv[nk + nd];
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
                store(0.0, nt, ni, pb, nullptr, gamma0, gamma);
            }
        }
    }
    if (sxi != nullptr)
    {
        const double *emissionproducts_ncombo = pb.emissionproducts + (std::size_t) ncombo * N;
        for (int32_t ni = 0; ni < N; ni++)
        {
            for (int32_t nj = 0; nj < N; nj++)
            {
                sxi[ni * N + nj] += pb.transitionprobs[ni * N + nj] * srun[ni * N + nj] * emissionproducts_ncombo[nj];
            }
        }
    }
}

}  // namespace tfb

#endif
