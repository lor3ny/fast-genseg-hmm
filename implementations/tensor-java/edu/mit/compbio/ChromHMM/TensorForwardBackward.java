package edu.mit.compbio.ChromHMM;

/**
 * The tensor forward-backward of implementations/tensor/ChromHMM.py (its numba kernels bricksJit, forwardJit and backwardJit),
 * in Java, for LearnModel and MakeSegmentation with -tensor. Same results as ChromHMM's forward-backward up to
 * rounding: the sums are taken in a different order.
 *
 * ChromHMM is a plain HMM, so the duration axis d of the tensor Viterbi for HSMMs becomes the position inside a
 * run of bins that show the same observation combination o. Inside such a run every step multiplies by the same
 * matrix M[o] = A * b_o (M[o][i][j] = a_ij P(o | state j)), so bin d of the run follows from the bin before the
 * run through the power M[o]^d:
 *   Brick[o][d]  = M[o]^d     d = 1..K, built once per parameter update               (Brick construction)
 *   forward      alpha[t + d] ~ alpha[t] Brick[o][d]   all d of a run in one product   (Brick update, sum over i)
 *   backward     beta[t - d]  ~ Brick[o][d] beta[t]                                    (Brick update, sum over j)
 * The forward pass only crosses the runs (one vector-matrix product per run). The backward pass rebuilds alpha
 * and beta inside each run with two Brick updates and computes the posteriors, the posterior sums per combination
 * and the expected transitions of the run's bins at once. The powers are scaled by their largest entry mu, and
 * since M P[d - 1] = mu[d] P[d], the normaliser of xi needs no extra matrix product.
 *
 * Arrays are flat so that every Brick update is N loops over K * N contiguous values. The Brick layouts are
 * forward[i][k * N + j] = backward[j][k * N + i] = P[k][i][j] for the powers k of all combinations, rows of length
 * npowers * N. The arithmetic is that of the numba kernels, operation for operation: the models come out identical
 * to the last digit. Unlike LLVM behind numba, HotSpot (Java 25) does not vectorise these loops: it vectorises a lone
 * axpy loop, but not the same loop inside a loop nest, nor the N x N update of the expected transitions.
 */
class TensorForwardBackward
{
    /**
     * The longest run one Brick covers; longer runs are cut into pieces (M^K = M^D M^(K - D), so any value gives
     * the same results up to rounding). 256 keeps the Bricks of a combination in the L2 cache with 8 states.
     */
    static int NMAXRUN = 256;

    /** Runs of bins 1..T-1 with the same observation combination, at most NMAXRUN bins each. */
    static class Runs
    {
        int[] combo;
        int[] first;
        int[] length;
        int nmaxlength;
    }

    /** Buffers kept by one thread from one call to the next. */
    static class Work
    {
        int[] nmaxpower = new int[0];
        int[] poweroffset = new int[0];
        double[] forward = new double[0];
        double[] backward = new double[0];
        double[] lognorm = new double[0];
        double[] muinv = new double[0];
        double[] alphastart = new double[0];
        double[] u = new double[0];
        double[] v = new double[0];
        double[] m = new double[0];
        double[] p = new double[0];
        double[] q = new double[0];
        double[] srun = new double[0];
    }

    static Runs[] makeRuns(int[][] observed)
    {
        Runs[] runs = new Runs[observed.length];
        for (int nseq = 0; nseq < observed.length; nseq++)
        {
            runs[nseq] = makeRuns(observed[nseq]);
        }
        return runs;
    }

    /** Cuts bins 1..T-1 into runs (bin 0 starts the forward pass on its own). */
    static Runs makeRuns(int[] obs)
    {
        int numtime = obs.length;
        int numruns = 0;
        int nbegin = 1;
        for (int nt = 2; nt <= numtime; nt++)
        {
            if ((nt == numtime) || (obs[nt] != obs[nt - 1]))
            {
                numruns += (nt - nbegin + NMAXRUN - 1) / NMAXRUN;
                nbegin = nt;
            }
        }
        Runs runs = new Runs();
        runs.combo = new int[numruns];
        runs.first = new int[numruns];
        runs.length = new int[numruns];
        int nrun = 0;
        nbegin = 1;
        for (int nt = 2; nt <= numtime; nt++)
        {
            if ((nt == numtime) || (obs[nt] != obs[nt - 1]))
            {
                // a run longer than NMAXRUN becomes several runs, NMAXRUN bins apart
                for (int nfirst = nbegin; nfirst < nt; nfirst += NMAXRUN)
                {
                    runs.combo[nrun] = obs[nfirst];
                    runs.first[nrun] = nfirst;
                    runs.length[nrun] = Math.min(NMAXRUN, nt - nfirst);
                    runs.nmaxlength = Math.max(runs.nmaxlength, runs.length[nrun]);
                    nrun++;
                }
                nbegin = nt;
            }
        }
        return runs;
    }

    static double[] grow(double[] array, int nsize)
    {
        return (array.length >= nsize) ? array : new double[nsize];
    }

    /**
     * Forward-backward on one chromosome. Returns its log-likelihood (the sum of the logs of ChromHMM's scale
     * factors) and adds to gammaObservedSum[combination][state] the posteriors of the bins showing each combination,
     * and to sxi[i][j] the expected transitions. Writes the posteriors of bin 0 to gamma0 and, unless gamma is null,
     * those of every bin to gamma[bin][state]. gammaObservedSum, sxi and gamma0 may be null when not needed.
     */
    static double estep(int[] obs, Runs runs, double[][] emissionproducts, double[] probinit, double[][] transitionprobs,
                        double[][] gammaObservedSum, double[][] sxi, double[] gamma0, double[][] gamma, Work work)
    {
        int numstates = probinit.length;
        int numcombo = emissionproducts.length;
        int numtime = obs.length;
        int numruns = runs.combo.length;

        //* Brick construction, for the combinations that have runs, up to the longest run of each
        if (work.nmaxpower.length < numcombo)
        {
            work.nmaxpower = new int[numcombo];
            work.poweroffset = new int[numcombo];
        }
        int[] nmaxpower = work.nmaxpower;
        int[] poweroffset = work.poweroffset;
        for (int ncombo = 0; ncombo < numcombo; ncombo++)
        {
            nmaxpower[ncombo] = 0;
        }
        for (int nrun = 0; nrun < numruns; nrun++)
        {
            nmaxpower[runs.combo[nrun]] = Math.max(nmaxpower[runs.combo[nrun]], runs.length[nrun]);
        }
        int npowers = 0;
        for (int ncombo = 0; ncombo < numcombo; ncombo++)
        {
            poweroffset[ncombo] = npowers;
            npowers += nmaxpower[ncombo];
        }
        int nrowlength = npowers * numstates;
        work.forward = grow(work.forward, numstates * nrowlength);
        work.backward = grow(work.backward, numstates * nrowlength);
        work.lognorm = grow(work.lognorm, npowers);
        work.muinv = grow(work.muinv, npowers);
        work.m = grow(work.m, numstates * numstates);
        work.p = grow(work.p, numstates * numstates);
        work.q = grow(work.q, numstates * numstates);
        double[] forward = work.forward, backward = work.backward, lognorm = work.lognorm, muinv = work.muinv;
        double[] m = work.m, p = work.p, q = work.q;

        for (int ncombo = 0; ncombo < numcombo; ncombo++)
        {
            if (nmaxpower[ncombo] == 0)
            {
                continue;
            }
            double[] emissionproducts_ncombo = emissionproducts[ncombo];
            for (int ni = 0; ni < numstates; ni++)
            {
                double[] transitionprobs_ni = transitionprobs[ni];
                for (int nj = 0; nj < numstates; nj++)
                {
                    m[ni * numstates + nj] = transitionprobs_ni[nj] * emissionproducts_ncombo[nj];
                }
            }
            for (int nd = 0; nd < nmaxpower[ncombo]; nd++)
            {
                int nk = poweroffset[ncombo] + nd;
                // q = P[d - 1] M, and q = M for d = 0
                if (nd == 0)
                {
                    System.arraycopy(m, 0, q, 0, numstates * numstates);
                }
                else
                {
                    for (int ni = 0; ni < numstates; ni++)
                    {
                        for (int nj = 0; nj < numstates; nj++)
                        {
                            double dsum = 0;
                            for (int nl = 0; nl < numstates; nl++)
                            {
                                dsum += p[ni * numstates + nl] * m[nl * numstates + nj];
                            }
                            q[ni * numstates + nj] = dsum;
                        }
                    }
                }
                double dmax = q[0];
                for (int nij = 1; nij < numstates * numstates; nij++)
                {
                    dmax = Math.max(dmax, q[nij]);
                }
                muinv[nk] = 1.0 / dmax;
                lognorm[nk] = Math.log(dmax) + ((nd > 0) ? lognorm[nk - 1] : 0.0);
                for (int ni = 0; ni < numstates; ni++)
                {
                    for (int nj = 0; nj < numstates; nj++)
                    {
                        double dval = q[ni * numstates + nj] / dmax;
                        p[ni * numstates + nj] = dval;
                        forward[ni * nrowlength + nk * numstates + nj] = dval;
                        backward[nj * nrowlength + nk * numstates + ni] = dval;
                    }
                }
            }
        }

        //* Forward pass over the runs: alphastart[r] = alpha at the bin before run r, alphastart[R] = alpha at the
        //* last bin, each summing to 1
        work.alphastart = grow(work.alphastart, (numruns + 1) * numstates);
        double[] alphastart = work.alphastart;
        double[] emissionproducts_first = emissionproducts[obs[0]];
        double dsum = 0;
        for (int nj = 0; nj < numstates; nj++)
        {
            alphastart[nj] = probinit[nj] * emissionproducts_first[nj];
            dsum += alphastart[nj];
        }
        for (int nj = 0; nj < numstates; nj++)
        {
            alphastart[nj] /= dsum;
        }
        double dloglike = Math.log(dsum);

        for (int nrun = 0; nrun < numruns; nrun++)
        {
            // alpha at the last bin of the run = alpha before the run times P[K - 1], the run's last power
            int nk = poweroffset[runs.combo[nrun]] + runs.length[nrun] - 1;
            int nin = nrun * numstates, nout = nin + numstates;
            dsum = 0;
            for (int nj = 0; nj < numstates; nj++)
            {
                double dval = 0;
                for (int ni = 0; ni < numstates; ni++)
                {
                    dval += alphastart[nin + ni] * forward[ni * nrowlength + nk * numstates + nj];
                }
                alphastart[nout + nj] = dval;
                dsum += dval;
            }
            for (int nj = 0; nj < numstates; nj++)
            {
                alphastart[nout + nj] /= dsum;
            }
            dloglike += lognorm[nk] + Math.log(dsum);
        }

        //* Backward pass over the runs, last to first
        int nmaxlength = runs.nmaxlength;
        work.u = grow(work.u, Math.max(nmaxlength, 1) * numstates);     // u[m] ~ alpha at bin nfirst - 1 + m
        work.v = grow(work.v, (nmaxlength + 1) * numstates);            // v[0] = beta at bin nlast, v[d + 1] = P[d] v[0]
        work.srun = grow(work.srun, numstates * numstates);
        double[] u = work.u, v = work.v, srun = work.srun;

        // last bin: beta = 1/N, so the posterior is alpha
        int nt = numtime - 1;
        for (int nj = 0; nj < numstates; nj++)
        {
            v[nj] = 1.0 / numstates;
        }
        double ddenom = 0;
        for (int ni = 0; ni < numstates; ni++)
        {
            ddenom += alphastart[numruns * numstates + ni] * v[ni];
        }
        for (int ni = 0; ni < numstates; ni++)
        {
            double dgamma = alphastart[numruns * numstates + ni] * v[ni];
            if (ddenom > 0)
            {
                dgamma /= ddenom;
            }
            store(dgamma, nt, ni, obs, gammaObservedSum, gamma0, gamma);
        }

        for (int nrun = numruns - 1; nrun >= 0; nrun--)
        {
            int ncombo = runs.combo[nrun];
            int nk = poweroffset[ncombo];
            int nfirst = runs.first[nrun];
            int nlength = runs.length[nrun];
            int nsize = nlength * numstates;
            int nbase = nk * numstates;

            // Brick update, sum over i: u[d + 1] = u[0] P[nk + d] for d < K - 1 (alpha at bins nfirst..nlast - 1)
            System.arraycopy(alphastart, nrun * numstates, u, 0, numstates);
            for (int ni = 0; ni < numstates; ni++)
            {
                double dalpha = u[ni];
                int nrow = ni * nrowlength + nbase;
                if (ni == 0)
                {
                    for (int n = 0; n < nsize - numstates; n++)
                    {
                        u[numstates + n] = dalpha * forward[nrow + n];
                    }
                }
                else
                {
                    for (int n = 0; n < nsize - numstates; n++)
                    {
                        u[numstates + n] += dalpha * forward[nrow + n];
                    }
                }
            }
            // Brick update, sum over j: v[d + 1] = P[nk + d] v[0] for d < K (beta at bins nlast - 1..nfirst - 1)
            for (int nj = 0; nj < numstates; nj++)
            {
                double dbeta = v[nj];
                int nrow = nj * nrowlength + nbase;
                if (nj == 0)
                {
                    for (int n = 0; n < nsize; n++)
                    {
                        v[numstates + n] = dbeta * backward[nrow + n];
                    }
                }
                else
                {
                    for (int n = 0; n < nsize; n++)
                    {
                        v[numstates + n] += dbeta * backward[nrow + n];
                    }
                }
            }

            // bin nt = nlast - 1 - d: alpha ~ u[K - 1 - d], beta ~ v[d + 1], beta at nt + 1 ~ v[d]
            if (sxi != null)
            {
                java.util.Arrays.fill(srun, 0, numstates * numstates, 0.0);
            }
            for (int nd = 0; nd < nlength; nd++)
            {
                int nm = nlength - 1 - nd;
                nt = nfirst - 1 + nm;
                int nu = nm * numstates, nv = (nd + 1) * numstates;
                ddenom = 0;
                for (int ni = 0; ni < numstates; ni++)
                {
                    ddenom += u[nu + ni] * v[nv + ni];
                }
                if (ddenom > 0)
                {
                    double dinv = 1.0 / ddenom;
                    double[] gammaObservedSum_nt = (gammaObservedSum == null) ? null : gammaObservedSum[obs[nt]];
                    double[] gamma_nt = (gamma == null) ? null : gamma[nt];
                    for (int ni = 0; ni < numstates; ni++)
                    {
                        double dgamma = u[nu + ni] * v[nv + ni] * dinv;
                        if (gammaObservedSum_nt != null)
                        {
                            gammaObservedSum_nt[ni] += dgamma;
                        }
                        if (gamma_nt != null)
                        {
                            gamma_nt[ni] = dgamma;
                        }
                    }
                    if ((nt == 0) && (gamma0 != null))
                    {
                        for (int ni = 0; ni < numstates; ni++)
                        {
                            gamma0[ni] = u[nu + ni] * v[nv + ni] * dinv;
                        }
                    }
                    if (sxi != null)
                    {
                        // xi[nt] = A * outer(u, b_o * v[d]) / (mu[d] * ddenom); A and b_o are applied once per run
                        double dscale = dinv * muinv[nk + nd];
                        int nvnext = nd * numstates;
                        for (int ni = 0; ni < numstates; ni++)
                        {
                            double da = u[nu + ni] * dscale;
                            int ns = ni * numstates;
                            for (int nj = 0; nj < numstates; nj++)
                            {
                                srun[ns + nj] += da * v[nvnext + nj];
                            }
                        }
                    }
                }
                else
                {
                    for (int ni = 0; ni < numstates; ni++)
                    {
                        store(0.0, nt, ni, obs, null, gamma0, gamma);
                    }
                }
            }
            if (sxi != null)
            {
                double[] emissionproducts_ncombo = emissionproducts[ncombo];
                for (int ni = 0; ni < numstates; ni++)
                {
                    double[] transitionprobs_ni = transitionprobs[ni];
                    double[] sxi_ni = sxi[ni];
                    for (int nj = 0; nj < numstates; nj++)
                    {
                        sxi_ni[nj] += transitionprobs_ni[nj] * srun[ni * numstates + nj] * emissionproducts_ncombo[nj];
                    }
                }
            }

            // beta at bin nfirst - 1, scaled to sum 1, is beta at the last bin of the previous run
            dsum = 0;
            for (int nj = 0; nj < numstates; nj++)
            {
                dsum += v[nsize + nj];
            }
            for (int nj = 0; nj < numstates; nj++)
            {
                v[nj] = v[nsize + nj] / dsum;
            }
        }
        return dloglike;
    }

    /** The posterior of state ns at bin nt: added to its combination's sum, kept for bin 0, written to gamma. */
    private static void store(double dgamma, int nt, int ns, int[] obs, double[][] gammaObservedSum, double[] gamma0,
                              double[][] gamma)
    {
        if (gammaObservedSum != null)
        {
            gammaObservedSum[obs[nt]][ns] += dgamma;
        }
        if ((nt == 0) && (gamma0 != null))
        {
            gamma0[ns] = dgamma;
        }
        if (gamma != null)
        {
            gamma[nt][ns] = dgamma;
        }
    }
}
