# ChromHMM.py - tensor formulation of ChromHMM in Python (from a line-by-line Python port, now removed), steps 3 and 4.
#
# Same commands, settings and output files as Java ChromHMM:
#   step 3  python3 implementations/tensor/ChromHMM.py LearnModel [-d convergedelta] [-noimage] [-p maxprocessors]
#                                                 binarydir outputdir numstates   (-init random, seed 999, -nobed)
#   step 4  python3 implementations/tensor/ChromHMM.py MakeSegmentation modelfile binarydir outputdir
# Step 2 (BinarizeBam) is unchanged: the binary files come from Java ChromHMM (chromhmm/ChromHMM.jar).
#
# Option --numba-jit=yes|no (default yes, anywhere on the command line, as in the port): the tensor
# forward-backward runs as loops compiled with numba, or as NumPy array operations (same results, slower).
#
# Option -p maxprocessors (LearnModel, as Java's -p): multicore training. As in Java, it also switches the
# default incremental EM to standard Baum-Welch: every iteration runs the E-step of each chromosome on its own
# thread (at most maxprocessors threads, 0 = one per CPU), then one M-step. Each thread runs the single-thread
# tensor forward-backward; Java has no parallelism inside a chromosome either.
# Option -noimage (LearnModel, as Java's -noimage): the emission and transition images are not written.
# Option -d convergedelta (LearnModel, as Java's -d): training stops once the log-likelihood gains less than this
# (default 0.001); a negative value turns the test off, so training always runs the 200 iterations.
#
# Only forward-backward, the loop over every bin, is rewritten. The M-step, the output files and the decoding
# rule are the port's code. The rewrite follows the tensor Viterbi for HSMMs (Brick construction, Brick
# update, reduction) with two changes: forward-backward reduces with a sum where Viterbi takes a maximum, and,
# since ChromHMM has no durations, the duration axis d becomes the position inside a run of bins that show the
# same observation combination o:
#   M[o]         = A * b_o      M[o][i, j] = a_ij P(o | state j): one step through a bin showing o
#   Brick[o, d]  = M[o]^d       d = 1..D, once per parameter update                     (Brick construction)
#   forward      alpha[t + d] ~ alpha[t] @ Brick[o, d]   all d of a run in one product   (Brick update, sum over i)
#   backward     beta[t - d]  ~ Brick[o, d] @ beta[t]                                    (Brick update, sum over j)
# The loop over bins becomes a loop over runs (one run every 50 to 600 bins on the H3K4me3 binary files).
# Posteriors and expected transitions have no dependency between bins: one tensor operation each, over all bins.
#
# The results equal Java's up to rounding, not to the last digit: the sums are taken in a different order.

import concurrent.futures
import math
import os
import queue
import sys
import time
from decimal import Decimal

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

EPSILONEMISSIONS = 10.0 ** -300
# D: the longest run one Brick covers; longer runs are split. NumPy pays a Python call per run, so it takes long
# Bricks; the compiled loops are faster when the Bricks of a combination fit in the L2 cache (256 * N * N doubles).
NMAXRUN = 1024
NMAXRUNJIT = 256


class JavaRandom:
    # java.util.Random, needed to reproduce ChromHMM's random file order and random initialization.
    def __init__(self, seed):
        self.seed = (seed ^ 0x5DEECE66D) & ((1 << 48) - 1)

    def next(self, bits):
        self.seed = (self.seed * 0x5DEECE66D + 0xB) & ((1 << 48) - 1)
        return self.seed >> (48 - bits)

    def nextDouble(self):
        return ((self.next(26) << 27) + self.next(27)) * 2.0 ** -53


def javaDouble(x):
    # Java's Double.toString, so the output files can be compared with diff.
    if x == 0 or 1e-3 <= abs(x) < 1e7:
        return repr(float(x))
    t = Decimal(repr(abs(float(x)))).normalize().as_tuple()
    digits = ''.join(map(str, t.digits))
    return ('-' if x < 0 else '') + digits[0] + '.' + (digits[1:] or '0') + 'E' + str(t.exponent + len(digits) - 1)


# ---------------------------------------------------------------------------------------------
# Steps 3 and 4: tensor forward-backward on one chromosome (shared by LearnModel and MakeSegmentation)
# ---------------------------------------------------------------------------------------------

def makeRuns(obs, nmaxrun=NMAXRUN):
    # Cuts bins 1..T-1 into runs of bins with the same observation combination, at most nmaxrun bins each
    # (bin 0 starts the forward pass on its own). Returns the combination, first bin and length of every run.
    numtime = len(obs)
    nchange = np.flatnonzero(obs[2:] != obs[1:-1]) + 2
    nstart = np.concatenate(([1], nchange))
    nend = np.concatenate((nchange, [numtime]))
    # a run longer than nmaxrun becomes several runs, nmaxrun bins apart
    npieces = (nend - nstart + nmaxrun - 1) // nmaxrun
    nrun = np.repeat(np.arange(len(nstart)), npieces)
    npiece = np.arange(len(nrun)) - np.repeat(np.cumsum(npieces) - npieces, npieces)
    runfirst = nstart[nrun] + npiece * nmaxrun
    runlength = np.minimum(nend[nrun] - runfirst, nmaxrun)
    return obs[runfirst], runfirst, runlength


def emissionProducts(traindataObservedValues, traindataNotMissing, emissionprobs):
    # P(combination | state) for every observation combination and state: the product over the marks of
    # emissionprobs[state, mark, value], missing marks left out (a (combination, state, mark) tensor reduced
    # over the marks). A combination whose products are all below EPSILONEMISSIONS gets EPSILONEMISSIONS in
    # every state, as in the port.
    markprobs = np.where(traindataObservedValues[:, None, :], emissionprobs[:, :, 1], emissionprobs[:, :, 0])
    emissionproducts = np.where(traindataNotMissing[:, None, :], markprobs, 1.0).prod(axis=2)
    emissionproducts[~(emissionproducts >= EPSILONEMISSIONS).any(axis=1)] = EPSILONEMISSIONS
    return emissionproducts


def buildBricks(emissionproducts, transitionprobs, runcombo, runlength):
    # Brick construction, once per parameter update. For each combination o that has runs:
    #   M = A * b_o, M[i, j] = a_ij P(o | j), and its powers M^d for d = 1..(longest run of o), the cumulative
    #   product along d (as the cumulative emission product of the HSMM Brick). They are built by doubling,
    #   M^(k+1..2k) = M^(1..k) @ M^k: log2(D) batched matrix products.
    # Each power is divided by its largest entry, whose log is kept in lognorm[d - 1], so long runs cannot underflow.
    # The powers are stored in two layouts, so that each run reads one contiguous block:
    #   forward  (i, d * N + j):  alpha @ forward[:, :K * N]  applies M^1..M^K to alpha
    #   backward (d * N + i, j):  backward[:K * N] @ beta     applies M^1..M^K to beta
    numstates = transitionprobs.shape[0]
    nmaxpower = np.zeros(len(emissionproducts), dtype=np.int64)
    np.maximum.at(nmaxpower, runcombo, runlength)

    bricks = [None] * len(emissionproducts)
    for o in np.flatnonzero(nmaxpower):
        npowers = nmaxpower[o]
        power = np.empty((npowers, numstates, numstates))
        lognorm = np.empty(npowers)
        m = transitionprobs * emissionproducts[o]
        power[0] = m / m.max()
        lognorm[0] = np.log(m.max())
        k = 1
        while k < npowers:
            n = min(k, npowers - k)
            p = power[:n] @ power[k - 1]                  # M^(k+1..k+n), relative to the factors of the two sides
            dmax = p.max(axis=(1, 2))
            power[k:k + n] = p / dmax[:, None, None]
            lognorm[k:k + n] = lognorm[:n] + lognorm[k - 1] + np.log(dmax)
            k += n
        bricks[o] = (power.transpose(1, 0, 2).reshape(numstates, npowers * numstates),
                     power.reshape(npowers * numstates, numstates), lognorm)
    return bricks


def forwardPass(obs, runs, bricks, emissionproducts, probinit, alpha):
    # Forward pass: alpha[t] = P(state at t | bins 0..t), each row summing to 1. Returns log P(bins 0..T-1).
    # Each run is one Brick update and sum over the previous state i, for all its bins at once.
    runcombo, runfirst, runlength = runs
    numstates = len(probinit)
    alpha0 = probinit * emissionproducts[obs[0]]
    alpha[0] = alpha0 / alpha0.sum()

    # log P(bins) = log of the sum of alpha0 + for every run, the log of its Brick factor lognorm[K - 1] and
    # of the sum of its last unnormalised alpha
    lastsum = np.empty(len(runcombo))
    lastlognorm = np.empty(len(runcombo))
    for nrun, (o, nfirst, nlength) in enumerate(zip(runcombo.tolist(), runfirst.tolist(), runlength.tolist())):
        forward, _, lognorm = bricks[o]
        u = (alpha[nfirst - 1] @ forward[:, :nlength * numstates]).reshape(nlength, numstates)
        dsum = u.sum(axis=1)
        np.divide(u, dsum[:, None], out=alpha[nfirst:nfirst + nlength])
        lastsum[nrun] = dsum[-1]
        lastlognorm[nrun] = lognorm[nlength - 1]
    return np.log(alpha0.sum()) + lastlognorm.sum() + np.log(lastsum).sum()


def backwardPass(runs, bricks, beta):
    # Backward pass: beta[t] proportional to P(bins t+1..T-1 | state at t), each row scaled to sum 1.
    # (The port divides by the forward scale instead; the posteriors are normalised in every bin, so the scale
    # of beta does not change them.) Each run, last to first, is one Brick update and sum over the next state j.
    runcombo, runfirst, runlength = runs
    numtime, numstates = beta.shape
    beta[numtime - 1] = 1.0 / numstates
    for o, nfirst, nlength in zip(runcombo[::-1].tolist(), runfirst[::-1].tolist(), runlength[::-1].tolist()):
        nlast = nfirst + nlength - 1
        # row d - 1 of v is beta at bin nlast - d
        v = (bricks[o][1][:nlength * numstates] @ beta[nlast]).reshape(nlength, numstates)[::-1]
        np.divide(v, v.sum(axis=1)[:, None], out=beta[nfirst - 1:nlast])


def posteriors(alpha, beta, gamma):
    # gamma[t] = P(state at t | all bins), every bin at once (left as alpha * beta where that is all 0, as the port)
    np.multiply(alpha, beta, out=gamma)
    ddenom = gamma.sum(axis=1)[:, None]
    np.divide(gamma, ddenom, out=gamma, where=ddenom > 0)


def transitionSums(obs, alpha, beta, emissionproducts, transitionprobs):
    # Expected number of i -> j transitions in the chromosome: the (T - 1, N, N) Brick
    #   xi[t, i, j] = alpha[t, i] a_ij P(obs[t + 1] | j) beta[t + 1, j], normalised to sum 1 in every bin,
    # summed over t. It factors as A * (alpha / norm)^T @ (b * beta): one matrix product over all bins.
    w = emissionproducts[obs[1:]] * beta[1:]                       # P(obs[t + 1] | j) beta[t + 1, j]
    dsum = (alpha[:-1] * (w @ transitionprobs.T)).sum(axis=1)       # sum over i and j of xi[t]
    scaledalpha = np.divide(alpha[:-1], dsum[:, None], out=np.zeros_like(alpha[:-1]), where=dsum[:, None] > 0)
    return transitionprobs * (scaledalpha.T @ w)


def observedSums(obs, gamma, numcombo):
    # Posterior of each state summed over the bins that show each combination: (combination, state).
    numstates = gamma.shape[1]
    nindex = (obs[:, None] * numstates + np.arange(numstates)).ravel()
    return np.bincount(nindex, weights=gamma.ravel(), minlength=numcombo * numstates).reshape(numcombo, numstates)


def forwardBackward(obs, runs, emissionproducts, probinit, transitionprobs, alpha, beta, gamma,
                    gammaObservedSum=None, sxi=None):
    # Tensor counterpart of forwardBackward in implementations/port/ChromHMM.py. Fills alpha, beta and gamma (posterior of
    # each state in each bin), adds the posterior sums per combination to gammaObservedSum and the expected
    # transitions to sxi when they are given, and returns log P(chromosome).
    bricks = buildBricks(emissionproducts, transitionprobs, runs[0], runs[2])
    dloglike = forwardPass(obs, runs, bricks, emissionproducts, probinit, alpha)
    backwardPass(runs, bricks, beta)
    posteriors(alpha, beta, gamma)
    if gammaObservedSum is not None:
        gammaObservedSum += observedSums(obs, gamma, len(emissionproducts))
    if sxi is not None:
        sxi += transitionSums(obs, alpha, beta, emissionproducts, transitionprobs)
    return dloglike


# ---------------------------------------------------------------------------------------------
# Steps 3 and 4: the same tensor forward-backward as loops, compiled with numba (--numba-jit=yes)
# ---------------------------------------------------------------------------------------------
# The NumPy version pays one Python call per run. Compiled, the loop over runs costs nothing, every Brick update
# becomes N axpy loops over the K * N contiguous values of a run, and three more changes pay off:
#  - the forward pass only crosses the runs: alpha at the end of a run is alpha before it @ P[K - 1], one product
#    per run, and that is all the log-likelihood needs. alpha is kept at run boundaries only;
#  - the backward pass rebuilds alpha inside each run from the boundary (the same Brick update as before, but
#    only where it is used) next to the run's betas, and computes the posteriors, the posterior sums per
#    combination and the expected transitions of the run's bins at once. alpha and beta of a bin are never
#    stored, nor normalised: the posteriors divide by their product anyway;
#  - the powers are built one at a time, P[d] = P[d - 1] @ M / mu[d] with mu[d] its largest entry, so mu is the
#    ratio of consecutive powers, M @ P[d - 1] = mu[d] P[d], and the normaliser of xi needs no matrix product:
#      sum_ij u[i] a_ij b_o[j] v[d][j] = u . (M @ v[d]) = mu[d] u . v[d + 1]     (v[d] = P[d - 1] @ beta_end)

def bricksJit(emissionproducts, transitionprobs, runcombo, runlength):
    # Brick construction for every combination that has runs. Power d of combination o (M^(d+1) divided by its
    # factor exp(lognorm)) is power nk = poweroffset[o] + d of the two layouts
    #   forward[i, nk * N + j] = backward[j, nk * N + i] = P[nk][i, j]
    # so that a run of length K reads K * N contiguous values of each of the N rows. muinv[nk] = 1 / mu[nk].
    numcombo, numstates = emissionproducts.shape
    nmaxpower = np.zeros(numcombo, dtype=np.int64)
    for nrun in range(runcombo.shape[0]):
        nmaxpower[runcombo[nrun]] = max(nmaxpower[runcombo[nrun]], runlength[nrun])
    poweroffset = np.zeros(numcombo, dtype=np.int64)
    npowers = 0
    for o in range(numcombo):
        poweroffset[o] = npowers
        npowers += nmaxpower[o]

    forward = np.empty((numstates, npowers * numstates))
    backward = np.empty((numstates, npowers * numstates))
    lognorm = np.empty(npowers)
    muinv = np.empty(npowers)
    m = np.empty((numstates, numstates))
    p = np.empty((numstates, numstates))
    q = np.empty((numstates, numstates))
    for o in range(numcombo):
        for ni in range(numstates):
            for nj in range(numstates):
                m[ni, nj] = transitionprobs[ni, nj] * emissionproducts[o, nj]
        for nd in range(nmaxpower[o]):
            nk = poweroffset[o] + nd
            # q = P[d - 1] @ M, and q = M for d = 0
            if nd == 0:
                q[:, :] = m
            else:
                for ni in range(numstates):
                    for nj in range(numstates):
                        dsum = 0.0
                        for nl in range(numstates):
                            dsum += p[ni, nl] * m[nl, nj]
                        q[ni, nj] = dsum
            dmax = q.max()
            muinv[nk] = 1.0 / dmax
            lognorm[nk] = np.log(dmax) + (lognorm[nk - 1] if nd > 0 else 0.0)
            for ni in range(numstates):
                for nj in range(numstates):
                    p[ni, nj] = q[ni, nj] / dmax
                    forward[ni, nk * numstates + nj] = p[ni, nj]
                    backward[nj, nk * numstates + ni] = p[ni, nj]
    return forward, backward, lognorm, muinv, poweroffset


def forwardJit(obs, runcombo, runlength, forward, lognorm, poweroffset, emissionproducts, probinit, alphastart):
    # Forward pass over the runs: alphastart[r] = alpha at the bin before run r, alphastart[R] = alpha at the last
    # bin, each summing to 1. Returns log P(bins 0..T-1) (the log of the sum of alpha0, plus for every run its
    # factor lognorm[K - 1] and the log of the sum of alpha at its last bin before normalising).
    numstates = probinit.shape[0]
    dsum = 0.0
    for nj in range(numstates):
        alphastart[0, nj] = probinit[nj] * emissionproducts[obs[0], nj]
        dsum += alphastart[0, nj]
    for nj in range(numstates):
        alphastart[0, nj] /= dsum
    dloglike = np.log(dsum)

    for nrun in range(runcombo.shape[0]):
        # alpha at the last bin of the run = alpha before the run @ P[K - 1], the run's last power
        nk = poweroffset[runcombo[nrun]] + runlength[nrun] - 1
        p = forward[:, nk * numstates:(nk + 1) * numstates]
        dsum = 0.0
        for nj in range(numstates):
            dval = 0.0
            for ni in range(numstates):
                dval += alphastart[nrun, ni] * p[ni, nj]
            alphastart[nrun + 1, nj] = dval
            dsum += dval
        for nj in range(numstates):
            alphastart[nrun + 1, nj] /= dsum
        dloglike += lognorm[nk] + np.log(dsum)
    return dloglike


def backwardJit(obs, runcombo, runfirst, runlength, forward, backward, muinv, poweroffset, emissionproducts,
                transitionprobs, alphastart, gamma, gammaObservedSum, sxi):
    # Backward pass over the runs, last to first. For each run (bins nfirst..nlast, nlast = nfirst + K - 1) it
    # expands alpha and beta over the run's bins with two Brick updates, then fills the posteriors of bins
    # nfirst - 1..nlast - 1, and adds their posterior sums per combination and their expected transitions.
    # The inner loops index views from 0 (numba guards computed indices against negative values, and the guard
    # stops the loop from being vectorised).
    numtime, numstates = gamma.shape
    numruns = runcombo.shape[0]
    nmaxlength = 0
    for nrun in range(numruns):
        nmaxlength = max(nmaxlength, runlength[nrun])
    u = np.empty((max(nmaxlength, 1), numstates))      # u[m] ~ alpha at bin nfirst - 1 + m
    v = np.empty((nmaxlength + 1, numstates))          # v[0] = beta at bin nlast (sum 1), v[d + 1] = P[d] @ v[0]
    uflat = u.reshape(u.shape[0] * numstates)
    vflat = v.reshape(v.shape[0] * numstates)
    srun = np.empty((numstates, numstates))

    # last bin: beta = 1/N, so the posterior is alpha
    nt = numtime - 1
    for nj in range(numstates):
        v[0, nj] = 1.0 / numstates
    ddenom = 0.0
    for ni in range(numstates):
        ddenom += alphastart[numruns, ni] * v[0, ni]
    for ni in range(numstates):
        gamma[nt, ni] = alphastart[numruns, ni] * v[0, ni]
        if ddenom > 0:
            gamma[nt, ni] /= ddenom
        gammaObservedSum[obs[nt], ni] += gamma[nt, ni]

    for nrun in range(numruns - 1, -1, -1):
        o = runcombo[nrun]
        nk = poweroffset[o]
        nfirst = runfirst[nrun]
        nlength = runlength[nrun]
        nsize = nlength * numstates

        # Brick update, sum over i: u[d + 1] = u[0] @ P[nk + d] for d < K - 1 (alpha at bins nfirst..nlast - 1)
        for ni in range(numstates):
            u[0, ni] = alphastart[nrun, ni]
        ublock = uflat[numstates:nsize]
        for ni in range(numstates):
            dalpha = u[0, ni]
            row = forward[ni, nk * numstates:nk * numstates + nsize - numstates]
            if ni == 0:
                for n in range(nsize - numstates):
                    ublock[n] = dalpha * row[n]
            else:
                for n in range(nsize - numstates):
                    ublock[n] += dalpha * row[n]
        # Brick update, sum over j: v[d + 1] = P[nk + d] @ v[0] for d < K (beta at bins nlast - 1..nfirst - 1)
        vblock = vflat[numstates:numstates + nsize]
        for nj in range(numstates):
            dbeta = v[0, nj]
            row = backward[nj, nk * numstates:nk * numstates + nsize]
            if nj == 0:
                for n in range(nsize):
                    vblock[n] = dbeta * row[n]
            else:
                for n in range(nsize):
                    vblock[n] += dbeta * row[n]

        # bin nt = nlast - 1 - d: alpha ~ u[K - 1 - d], beta ~ v[d + 1], beta at nt + 1 ~ v[d]
        srun[:, :] = 0.0
        for nd in range(nlength):
            nm = nlength - 1 - nd
            nt = nfirst - 1 + nm
            ddenom = 0.0
            for ni in range(numstates):
                ddenom += u[nm, ni] * v[nd + 1, ni]
            nobs = obs[nt]
            if ddenom > 0:
                dinv = 1.0 / ddenom
                for ni in range(numstates):
                    gamma[nt, ni] = u[nm, ni] * v[nd + 1, ni] * dinv
                    gammaObservedSum[nobs, ni] += gamma[nt, ni]
                # xi[nt] = A * outer(u, b_o * v[d]) / (mu[d] * ddenom); A and b_o are applied once per run
                dscale = dinv * muinv[nk + nd]
                for ni in range(numstates):
                    da = u[nm, ni] * dscale
                    for nj in range(numstates):
                        srun[ni, nj] += da * v[nd, nj]
            else:
                for ni in range(numstates):
                    gamma[nt, ni] = 0.0
        for ni in range(numstates):
            for nj in range(numstates):
                sxi[ni, nj] += transitionprobs[ni, nj] * srun[ni, nj] * emissionproducts[o, nj]

        # beta at bin nfirst - 1, scaled to sum 1, is beta at the last bin of the previous run
        dsum = 0.0
        for nj in range(numstates):
            dsum += v[nlength, nj]
        for nj in range(numstates):
            v[0, nj] = v[nlength, nj] / dsum


def forwardBackwardJit(obs, runs, emissionproducts, probinit, transitionprobs, alpha, beta, gamma,
                       gammaObservedSum=None, sxi=None):
    # forwardBackward with the loop kernels above (--numba-jit=yes): same arguments and results, except that
    # alpha and beta are not filled (alpha is kept at run boundaries only, beta run by run).
    runcombo, runfirst, runlength = runs
    if gammaObservedSum is None:
        gammaObservedSum = np.zeros(emissionproducts.shape)
    if sxi is None:
        sxi = np.zeros(transitionprobs.shape)
    forward, backward, lognorm, muinv, poweroffset = bricksJit(emissionproducts, transitionprobs, runcombo, runlength)
    alphastart = np.empty((len(runcombo) + 1, len(probinit)))
    dloglike = forwardJit(obs, runcombo, runlength, forward, lognorm, poweroffset, emissionproducts, probinit,
                          alphastart)
    backwardJit(obs, runcombo, runfirst, runlength, forward, backward, muinv, poweroffset, emissionproducts,
                transitionprobs, alphastart, gamma, gammaObservedSum, sxi)
    return dloglike


def jitCompile(bcache=False):
    # Compiles the three loop kernels with numba, with the port's options. Without it they run as plain Python.
    # The command line keeps the compiled code in implementations/tensor/__pycache__ (bcache=True, as the port). A cache entry
    # records the module's name, so tests and benchmarks, which load this file under another name, compile anew.
    # nogil: the kernels release Python's lock, so the threads of -p run them at the same time.
    import numba
    global bricksJit, forwardJit, backwardJit
    jit = numba.njit(cache=bcache, error_model='numpy', nogil=True)
    bricksJit, forwardJit, backwardJit = jit(bricksJit), jit(forwardJit), jit(backwardJit)


# ---------------------------------------------------------------------------------------------
# Steps 3 and 4: the model
# ---------------------------------------------------------------------------------------------

class ChromHMM:

    def __init__(self, szinputdir, szoutputdir, numstates=0, nseed=None, szInitFile=None, nmaxprocessors=None,
                 bprintimage=True):
        # Steps 3 and 4: constructor (ChromHMM.java:732 for LearnModel, ChromHMM.java:888 for MakeSegmentation).
        # LearnModel gives numstates and the seed, MakeSegmentation gives the model file.
        # nmaxprocessors is LearnModel's -p (None: incremental EM on one thread), bprintimage is False with -noimage.
        self.szinputdir = szinputdir
        self.szoutputdir = szoutputdir
        self.numstates = numstates
        self.szInitFile = szInitFile
        self.nmaxprocessors = nmaxprocessors
        self.bprintimage = bprintimage
        self.nbinsize = 200
        self.numbuckets = 2
        self.nmaxiterations = 200
        self.dconvergediff = 0.001
        self.nzerotransitionpower = 8
        self.chorder = 'E'
        self.szorder = 'Emission'
        # with -init random the seed is added to the output file names (model_8_999.txt)
        self.szoutfileID = '' if nseed is None else str(nseed)
        self.szunderscoreoutfileID = '' if nseed is None else '_' + str(nseed)
        self.theRandom = None if nseed is None else JavaRandom(nseed)

        self.loadData()
        if szInitFile is not None:
            self.loadModel()
        self.stateordering = list(range(self.numstates))
        self.colordering = list(range(self.numdatasets))

    def loadData(self):
        # Steps 3 and 4 (ChromHMM.java:13064). Reads every *_binary* file of szinputdir.
        # Each bin is stored as the index of its observation combination (the row of 0/1/2, one per mark).
        self.chromfiles = sorted(f for f in os.listdir(self.szinputdir) if '_binary' in f and not f.startswith('.'))
        if self.theRandom is not None:
            # LearnModel visits the chromosomes in a random order drawn from the seed
            drandom = [self.theRandom.nextDouble() for _ in self.chromfiles]
            self.chromfiles = [self.chromfiles[ni] for ni in sorted(range(len(self.chromfiles)), key=lambda ni: drandom[ni])]

        self.cellSeq = []
        self.chromSeq = []
        self.traindataObservedIndex = []
        hmObserved = {}
        for szfile in self.chromfiles:
            with open(self.szinputdir + '/' + szfile) as br:
                st = br.readline().split('\t')
                self.cellSeq.append(st[0].strip())
                self.chromSeq.append(st[1].strip())
                self.datasets = [sz.strip() for sz in br.readline().rstrip('\n').split('\t')]
                self.numdatasets = len(self.datasets)
                traindataObservedIndex_nfile = []
                for szLine in br:
                    szcombo = ''.join(szLine.split()[:self.numdatasets])
                    if szcombo not in hmObserved:
                        hmObserved[szcombo] = len(hmObserved)
                    traindataObservedIndex_nfile.append(hmObserved[szcombo])
            self.traindataObservedIndex.append(np.array(traindataObservedIndex_nfile, dtype=np.int64))

        # value and presence of each mark in each combination
        self.traindataObservedValues = np.array([[ch == '1' for ch in sz] for sz in hmObserved])
        self.traindataNotMissing = np.array([[ch != '2' for ch in sz] for sz in hmObserved])
        # runs of bins with the same combination in each chromosome: the steps of the tensor forward-backward
        self.runs = [makeRuns(obs, NMAXRUN) for obs in self.traindataObservedIndex]

    def buildModel(self):
        # Step 3 (ChromHMM.java:1021). -init random: random starting parameters, then EM.
        self.randomlyInitializeParams()
        self.trainParameters()

    def randomlyInitializeParams(self):
        # Step 3 (ChromHMM.java:2830). Uniform random values, each distribution normalised to 1.
        numstates = self.numstates
        self.probinit = np.zeros(numstates)
        dsum = 0.0
        for ni in range(numstates):
            self.probinit[ni] = self.theRandom.nextDouble()
            dsum += self.probinit[ni]
        for ni in range(numstates):
            self.probinit[ni] /= dsum

        # elim[ni, nj] = True once a transition has been set to 0 for good
        self.elim = np.zeros((numstates, numstates), dtype=bool)
        self.transitionprobs = np.zeros((numstates, numstates))
        for ni in range(numstates):
            dsum = 0.0
            for nj in range(numstates):
                self.transitionprobs[ni, nj] = self.theRandom.nextDouble()
                dsum += self.transitionprobs[ni, nj]
            for nj in range(numstates):
                self.transitionprobs[ni, nj] /= dsum

        # emissionprobs[state, mark, 0 or 1]
        self.emissionprobs = np.zeros((numstates, self.numdatasets, self.numbuckets))
        for ni in range(numstates):
            for nj in range(self.numdatasets):
                dsum = 0.0
                for nk in range(self.numbuckets):
                    dval = self.theRandom.nextDouble()
                    dsum += dval
                    self.emissionprobs[ni, nj, nk] = dval
                for nk in range(self.numbuckets):
                    self.emissionprobs[ni, nj, nk] /= dsum

    def trainParameters(self):
        # Step 3. Without -p (ChromHMM.java:9000): incremental EM. Every chromosome keeps its own expected counts;
        # in iteration 1 the M-step runs after the last chromosome, afterwards after every chromosome,
        # always summing the newest counts of all chromosomes.
        # With -p (ChromHMM.java:12098): standard Baum-Welch. Every iteration runs the E-step of all chromosomes
        # with the same parameters, one chromosome per thread, then one M-step on the summed counts.
        # The E-step is the tensor forward-backward. The M-step is the port's code: it costs O(numstates^2)
        # per update, independent of the number of bins.
        numstates = self.numstates
        numseq = len(self.traindataObservedIndex)
        numcombo = len(self.traindataObservedValues)
        # combinations in which each mark is 1, and in which it is 0 (a missing mark is neither)
        markone = (self.traindataObservedValues & self.traindataNotMissing).astype(float)
        markzero = (~self.traindataObservedValues & self.traindataNotMissing).astype(float)

        numprocessors = 1
        if self.nmaxprocessors is not None:
            # one thread per chromosome, at most maxprocessors (0 = no limit) and the CPUs this process may use
            numprocessors = min(numseq, getattr(os, 'process_cpu_count', os.cpu_count)())
            if self.nmaxprocessors > 0:
                numprocessors = min(numprocessors, self.nmaxprocessors)
            print('Using %d thread%s for Baum-Welch training' % (numprocessors, '' if numprocessors == 1 else 's'))
        threads = concurrent.futures.ThreadPoolExecutor(numprocessors)

        # E-step buffers, one set per thread: alpha, beta, gamma, posterior sums per combination
        nmaxtime = max(len(obs) for obs in self.traindataObservedIndex)
        buffers = queue.SimpleQueue()
        for _ in range(numprocessors):
            buffers.put((np.zeros((nmaxtime, numstates)), np.zeros((nmaxtime, numstates)),
                         np.zeros((nmaxtime, numstates)), np.zeros((numcombo, numstates))))
        # log-likelihood and expected counts of each chromosome, from its latest E-step
        dloglikestore = [0.0] * numseq
        gammainitstore = np.zeros((numseq, numstates))
        sxistore = np.zeros((numseq, numstates, numstates))
        gammaksumstore = np.zeros((numseq, numstates, self.numdatasets, self.numbuckets))

        def estep(nseq, emissionproducts):
            # E-step on chromosome nseq with the current parameters, on a free set of buffers
            alpha, beta, gamma, gammaObservedSum = buffers.get()
            obs = self.traindataObservedIndex[nseq]
            numtime = len(obs)
            gammaObservedSum[:] = 0
            sxistore[nseq] = 0
            dloglikestore[nseq] = forwardBackward(obs, self.runs[nseq], emissionproducts, self.probinit,
                                                  self.transitionprobs, alpha[:numtime], beta[:numtime],
                                                  gamma[:numtime], gammaObservedSum, sxistore[nseq])
            gammainitstore[nseq] = gamma[0]
            # expected number of bins with each mark value in each state:
            # (state, combination) posterior sums times (combination, mark) indicators
            gammaksumstore[nseq, :, :, 1] = gammaObservedSum.T @ markone
            gammaksumstore[nseq, :, :, 0] = gammaObservedSum.T @ markzero
            buffers.put((alpha, beta, gamma, gammaObservedSum))

        ltimeitr = time.time()
        dprevloglike = -math.inf
        niteration = 1
        bconverged = False
        while not bconverged:
            self.dloglike = 0.0
            if self.nmaxprocessors is None:
                for nseq in range(numseq):
                    estep(nseq, emissionProducts(self.traindataObservedValues, self.traindataNotMissing,
                                                 self.emissionprobs))
                    self.dloglike += dloglikestore[nseq]
                    if niteration > 1 or nseq == numseq - 1:
                        self.updateParameters(gammainitstore, sxistore, gammaksumstore)
            else:
                # all chromosomes with the same parameters, one per thread; the M-step waits for all of them
                emissionproducts = emissionProducts(self.traindataObservedValues, self.traindataNotMissing,
                                                    self.emissionprobs)
                list(threads.map(lambda nseq: estep(nseq, emissionproducts), range(numseq)))
                self.updateParameters(gammainitstore, sxistore, gammaksumstore)
                for nseq in range(numseq):
                    self.dloglike += dloglikestore[nseq]

            ddiff = self.dloglike - dprevloglike
            dprevloglike = self.dloglike

            # the output files are rewritten after every iteration
            self.makeStateOrdering()
            self.makeColOrdering()
            self.printTransitionTable(niteration)
            self.printEmissionTable(niteration)
            if self.bprintimage:
                self.printEmissionImage(niteration)
                self.printTransitionImage(niteration)
            self.printParametersToFile(niteration)

            dtimechange = time.time() - ltimeitr
            bconverged = niteration >= self.nmaxiterations or (ddiff < self.dconvergediff and self.dconvergediff >= 0)
            if niteration == 1:
                print('%10s %25s %10s %20s' % ('Iteration', 'Estimated Log Likelihood', 'Change', 'Total Time (secs)'))
                print('%10s %25s %10s %20s' % (niteration, '%.3f' % self.dloglike, '-', '%.1f' % dtimechange))
            else:
                print('%10s %25s %10s %20s' % (niteration, '%.3f' % self.dloglike, '%.3f' % ddiff, '%.1f' % dtimechange))
            niteration += 1
        threads.shutdown()

    def updateParameters(self, gammainitstore, sxistore, gammaksumstore):
        # Step 3, M-step (ChromHMM.java:9726 without -p, ChromHMM.java:12470 with -p): sums the expected counts
        # of all chromosomes and normalises
        numstates = self.numstates
        numseq = len(gammainitstore)
        dzerotransitioncutoff = 10.0 ** -self.nzerotransitionpower
        dsum = 0.0
        for ni in range(numstates):
            dgammainitsum = 0.0
            for nitr in range(numseq):
                dgammainitsum += gammainitstore[nitr, ni]
            self.probinit[ni] = dgammainitsum
            dsum += dgammainitsum
        for ni in range(numstates):
            self.probinit[ni] /= dsum

        # transitions below 1e-8 are set to 0 for the rest of the training
        bchange = False
        for ni in range(numstates):
            dsum = 0.0
            for nj in range(numstates):
                if not self.elim[ni, nj]:
                    dsxistoreitr = 0.0
                    for nitr in range(numseq):
                        dsxistoreitr += sxistore[nitr, ni, nj]
                    self.transitionprobs[ni, nj] = dsxistoreitr
                    dsum += dsxistoreitr
            for nj in range(numstates):
                if not self.elim[ni, nj]:
                    self.transitionprobs[ni, nj] /= dsum
                    if self.transitionprobs[ni, nj] < dzerotransitioncutoff and ni != nj:
                        self.elim[ni, nj] = True
                        bchange = True
                        self.transitionprobs[ni, nj] = 0
        if bchange:
            for ni in range(numstates):
                ddenom = 0.0
                for nj in range(numstates):
                    if not self.elim[ni, nj]:
                        ddenom += self.transitionprobs[ni, nj]
                for nj in range(numstates):
                    self.transitionprobs[ni, nj] /= ddenom

        for ns in range(numstates):
            for nmark in range(self.numdatasets):
                dgammadenom = 0.0
                for nbucket in range(self.numbuckets):
                    self.emissionprobs[ns, nmark, nbucket] = 0
                    for nitr in range(numseq):
                        self.emissionprobs[ns, nmark, nbucket] += gammaksumstore[nitr, ns, nmark, nbucket]
                    dgammadenom += self.emissionprobs[ns, nmark, nbucket]
                if dgammadenom > 0:
                    for nbucket in range(self.numbuckets):
                        self.emissionprobs[ns, nmark, nbucket] /= dgammadenom

    def makeStateOrdering(self):
        # Step 3 (ChromHMM.java:1237). Orders the states by similarity of their emissions.
        # Only changes the order in the output files (with one mark it is always 1..numstates).
        self.makeOrderingCorrelation(self.emissionprobs[:, :, 1], self.stateordering)

    def makeColOrdering(self):
        # Step 3 (ChromHMM.java:1265). Same ordering for the marks (columns of the emission table).
        self.makeOrderingCorrelation(self.emissionprobs[:, :, 1].T, self.colordering)

    def makeOrderingCorrelation(self, data, ordering):
        # Step 3 (ChromHMM.java:1352). Greedy path through the rows of data, each time moving to the closest
        # unvisited row (distance sqrt(1 - correlation)); keeps the start row with the shortest path.
        nrows = len(ordering)
        correlationdistance = np.zeros((nrows, nrows))
        for ni in range(nrows):
            for nj in range(nrows):
                # Pearson correlation (Util.correlation), 0 when a row has no variance
                dsumx = dsumy = dsumxsq = dsumysq = dsumxy = 0.0
                for nindex in range(len(data[ni])):
                    dsumx += data[ni][nindex]
                    dsumy += data[nj][nindex]
                    dsumxsq += data[ni][nindex] * data[ni][nindex]
                    dsumysq += data[nj][nindex] * data[nj][nindex]
                    dsumxy += data[ni][nindex] * data[nj][nindex]
                numvalues = len(data[ni])
                dvarx = dsumxsq - dsumx * dsumx / numvalues
                dvary = dsumysq - dsumy * dsumy / numvalues
                if dvarx * dvary <= 0:
                    dcoeff = 0.0
                else:
                    dcoeff = (dsumxy - dsumx * dsumy / numvalues) / math.sqrt(dvarx * dvary)
                correlationdistance[ni, nj] = math.sqrt(1 - dcoeff) if dcoeff <= 1 else math.nan

        dmintotsum = sys.float_info.max
        for ninitrow in range(nrows):
            temproworder = [ninitrow]
            assignedrow = [False] * nrows
            assignedrow[ninitrow] = True
            dtotsum = 0.0
            nprevminrow = ninitrow
            for ncurrow in range(1, nrows):
                dmindist = sys.float_info.max
                nminrow = 0
                for nrow in range(nrows):
                    if not assignedrow[nrow] and correlationdistance[nrow, nprevminrow] < dmindist:
                        dmindist = correlationdistance[nrow, nprevminrow]
                        nminrow = nrow
                dtotsum += dmindist
                temproworder.append(nminrow)
                assignedrow[nminrow] = True
                nprevminrow = nminrow
            if dtotsum < dmintotsum:
                dmintotsum = dtotsum
                ordering[:] = temproworder

    def printTransitionTable(self, niteration):
        # Step 3 (ChromHMM.java:1633). transitions_<numstates>_<seed>.txt
        szfile = '%s/transitions_%d%s.txt' % (self.szoutputdir, self.numstates, self.szunderscoreoutfileID)
        if niteration <= 1:
            print('Writing to file ' + szfile)
        with open(szfile, 'w') as pw:
            pw.write('State (from\\to) (' + self.szorder + ' order)')
            for ni in range(self.numstates):
                pw.write('\t' + str(ni + 1))
            pw.write('\n')
            for ni in range(self.numstates):
                pw.write(str(ni + 1))
                for nj in range(self.numstates):
                    pw.write('\t' + javaDouble(self.transitionprobs[self.stateordering[ni], self.stateordering[nj]]))
                pw.write('\n')

    def printEmissionTable(self, niteration):
        # Step 3 (ChromHMM.java:1579). emissions_<numstates>_<seed>.txt: P(mark = 1 | state)
        szfile = '%s/emissions_%d%s.txt' % (self.szoutputdir, self.numstates, self.szunderscoreoutfileID)
        if niteration <= 1:
            print('Writing to file ' + szfile)
        with open(szfile, 'w') as pw:
            pw.write('State (' + self.szorder + ' order)')
            for ni in range(self.numdatasets):
                pw.write('\t' + self.datasets[self.colordering[ni]])
            pw.write('\n')
            for ni in range(self.numstates):
                pw.write(str(ni + 1))
                for nj in range(self.numdatasets):
                    pw.write('\t' + javaDouble(self.emissionprobs[self.stateordering[ni], self.colordering[nj], 1]))
                pw.write('\n')

    def printEmissionImage(self, niteration):
        # Step 3 (ChromHMM.java:1500). Heatmap of the emission table (.svg and .png).
        sorteddata = self.emissionprobs[self.stateordering][:, self.colordering, 1]
        szfileprefix = '%s/emissions_%d%s' % (self.szoutputdir, self.numstates, self.szunderscoreoutfileID)
        fig, ax = plt.subplots()
        ax.imshow(sorteddata, cmap=LinearSegmentedColormap.from_list('', ['white', 'blue']), aspect='auto')
        ax.set_title('Emission Parameters')
        ax.set_xlabel('Mark')
        ax.set_ylabel('State (' + self.szorder + ' order)')
        ax.set_xticks(range(self.numdatasets), [self.datasets[ni] for ni in self.colordering])
        ax.set_yticks(range(self.numstates), [str(ni + 1) for ni in range(self.numstates)])
        fig.savefig(szfileprefix + '.svg')
        fig.savefig(szfileprefix + '.png')
        plt.close(fig)
        if niteration <= 1:
            print('Writing to file ' + szfileprefix + '.svg')
            print('Writing to file ' + szfileprefix + '.png')

    def printTransitionImage(self, niteration):
        # Step 3 (ChromHMM.java:1424). Heatmap of the transition table (.png and .svg).
        sorteddata = self.transitionprobs[self.stateordering][:, self.stateordering]
        szfileprefix = '%s/transitions_%d%s' % (self.szoutputdir, self.numstates, self.szunderscoreoutfileID)
        statelabels = [str(ni + 1) for ni in range(self.numstates)]
        fig, ax = plt.subplots()
        ax.imshow(sorteddata, cmap=LinearSegmentedColormap.from_list('', ['white', 'blue']))
        ax.set_title('Transition Parameters')
        ax.set_xlabel('State To (' + self.szorder + ' order)')
        ax.set_ylabel('State From (' + self.szorder + ' order)')
        ax.set_xticks(range(self.numstates), statelabels)
        ax.set_yticks(range(self.numstates), statelabels)
        fig.savefig(szfileprefix + '.png')
        fig.savefig(szfileprefix + '.svg')
        plt.close(fig)
        if niteration <= 1:
            print('Writing to file ' + szfileprefix + '.png')
            print('Writing to file ' + szfileprefix + '.svg')

    def printParametersToFile(self, niteration):
        # Step 3 (ChromHMM.java:1696). model_<numstates>_<seed>.txt, the file read back by MakeSegmentation.
        szfile = '%s/model_%d%s.txt' % (self.szoutputdir, self.numstates, self.szunderscoreoutfileID)
        if niteration <= 1:
            print('Writing to file ' + szfile)
        with open(szfile, 'w') as pw:
            pw.write('%d\t%d\t%s\t%s\t%d\n' % (self.numstates, self.numdatasets, self.chorder, javaDouble(self.dloglike), niteration))
            for ni in range(self.numstates):
                pw.write('probinit\t%d\t%s\n' % (ni + 1, javaDouble(self.probinit[self.stateordering[ni]])))
            for ni in range(self.numstates):
                for nj in range(self.numstates):
                    pw.write('transitionprobs\t%d\t%d\t%s\n' % (ni + 1, nj + 1, javaDouble(self.transitionprobs[self.stateordering[ni], self.stateordering[nj]])))
            for ni in range(self.numstates):
                for nj in range(self.numdatasets):
                    for nk in range(self.numbuckets):
                        pw.write('emissionprobs\t%d\t%d\t%s\t%d\t%s\n' % (ni + 1, nj, self.datasets[nj], nk, javaDouble(self.emissionprobs[self.stateordering[ni], nj, nk])))

    def loadModel(self):
        # Step 4 (ChromHMM.java:2919). Loads the model without smoothing.
        self.loadModelSmooth(0, 0)

    def loadModelSmooth(self, dproceduresmoothemission, dproceduresmoothtransition):
        # Step 4 (ChromHMM.java:2930). Reads probinit, transitionprobs and emissionprobs from the model file.
        with open(self.szInitFile) as br:
            st = br.readline().split('\t')
            self.numstates = int(st[0])
            self.numdatasets = int(st[1])
            self.chorder = st[2].strip()[0]
            self.probinit = np.zeros(self.numstates)
            self.transitionprobs = np.zeros((self.numstates, self.numstates))
            self.emissionprobs = np.zeros((self.numstates, self.numdatasets, self.numbuckets))
            for szLine in br:
                st = szLine.rstrip('\n').split('\t')
                if st[0] == 'probinit':
                    self.probinit[int(st[1]) - 1] = float(st[2])
                elif st[0] == 'transitionprobs':
                    self.transitionprobs[int(st[1]) - 1, int(st[2]) - 1] = \
                        dproceduresmoothtransition / self.numstates + (1 - dproceduresmoothtransition) * float(st[3])
                elif st[0] == 'emissionprobs':
                    self.emissionprobs[int(st[1]) - 1, int(st[2]), int(st[4])] = \
                        dproceduresmoothemission / self.numbuckets + (1 - dproceduresmoothemission) * float(st[5])

    def makeSegmentation(self):
        # Step 4 (ChromHMM.java:6187). Posterior decoding: forward-backward on each chromosome, every bin gets
        # the state with the highest posterior, runs of bins with the same state become one BED line.
        numstates = self.numstates
        nmaxtime = max(len(obs) for obs in self.traindataObservedIndex)
        alpha = np.zeros((nmaxtime, numstates))
        beta = np.zeros((nmaxtime, numstates))
        gamma = np.zeros((nmaxtime, numstates))
        emissionproducts = emissionProducts(self.traindataObservedValues, self.traindataNotMissing, self.emissionprobs)

        # one BED file per cell, chromosomes in file name order
        hmcellToFourColPW = {}
        for nordered_nseq in sorted(range(len(self.chromfiles)), key=lambda ni: self.chromfiles[ni]):
            szcell = self.cellSeq[nordered_nseq]
            szactualchrom = self.chromSeq[nordered_nseq]
            pwbed = hmcellToFourColPW.get(szcell)
            if pwbed is None:
                szprefix = (szcell + '_' if szcell else '') + str(numstates) + self.szunderscoreoutfileID
                szsegmentoutfilename = self.szoutputdir + '/' + szprefix + '_segments.bed'
                pwbed = open(szsegmentoutfilename, 'w')
                print('Writing to file ' + szsegmentoutfilename)
                hmcellToFourColPW[szcell] = pwbed

            obs = self.traindataObservedIndex[nordered_nseq]
            numtime = len(obs)
            forwardBackward(obs, self.runs[nordered_nseq], emissionproducts, self.probinit, self.transitionprobs,
                            alpha[:numtime], beta[:numtime], gamma[:numtime])

            # state with the highest posterior (the first one on ties, like the strict '>' in Java)
            nmaxstate = np.argmax(gamma[:numtime][:, self.stateordering], axis=1)

            # one line per run of equal states: chrom, start, end, state
            nchange = np.flatnonzero(nmaxstate[1:] != nmaxstate[:-1]) + 1
            for nstart, nend in zip(np.concatenate(([0], nchange)), np.concatenate((nchange, [numtime]))):
                pwbed.write('%s\t%d\t%d\t%s%d\n' % (szactualchrom, nstart * self.nbinsize, nend * self.nbinsize,
                                                    self.chorder, nmaxstate[nstart] + 1))

        for pwbed in hmcellToFourColPW.values():
            pwbed.close()


if __name__ == '__main__':
    # --numba-jit=yes (default) runs the loop kernels compiled with numba, --numba-jit=no the NumPy operations
    bnumbajit = True
    args = []
    for arg in sys.argv[1:]:
        if arg.startswith('--numba-jit='):
            bnumbajit = (arg == '--numba-jit=yes')
        else:
            args.append(arg)
    if bnumbajit:
        jitCompile(bcache=True)
        forwardBackward = forwardBackwardJit
        NMAXRUN = NMAXRUNJIT

    szcommand = args[0]

    if szcommand == 'LearnModel':
        # Step 3: LearnModel [-d convergedelta] [-noimage] [-p maxprocessors] binarydir outputdir numstates
        #         (= Java -init random -nobed, seed 999)
        nmaxprocessors = None
        bprintimage = True
        dconvergediff = 0.001
        while args[1] in ('-d', '-p', '-noimage'):
            if args[1] == '-p':
                nmaxprocessors = int(args.pop(2))
            elif args[1] == '-d':
                dconvergediff = float(args.pop(2))
            else:
                bprintimage = False
            del args[1]
        os.makedirs(args[2], exist_ok=True)
        theHMM = ChromHMM(args[1], args[2], numstates=int(args[3]), nseed=999, nmaxprocessors=nmaxprocessors,
                          bprintimage=bprintimage)
        theHMM.dconvergediff = dconvergediff
        theHMM.buildModel()

    elif szcommand == 'MakeSegmentation':
        # Step 4: MakeSegmentation modelfile binarydir outputdir
        os.makedirs(args[3], exist_ok=True)
        theHMM = ChromHMM(args[2], args[3], szInitFile=args[1])
        theHMM.makeSegmentation()
