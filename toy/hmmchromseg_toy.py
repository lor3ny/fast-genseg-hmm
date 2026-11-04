"""HMMChromSeg in Python: EpiSegMix's HMM training and decoding, for Gaussian marks.

A single-threaded rewrite of HMMChromSeg (baseline/episegmix/HMM: main.cpp, HMM.cpp, HMM_io.cpp),
plain HMM only, meant to be read. It takes HMMChromSeg's command line and files, and gives the
same results on the same input (compare_hmmchromseg.py checks that):

    python hmmchromseg_toy.py -t -m init.json -c counts.txt -r regions.txt -i 300 -e 0.1 \\
        -o final_model.json -v viterbi.txt -d posterior.txt [--timing timing.json]

THE MODEL
    The genome is cut into 200 bp bins. Bin t has one read count per histone mark,
    x_t = (x_t1, ..., x_tM), and a hidden chromatin state s_t, one of N.
      * The states form a Markov chain:   P(s_0 = i) = pi_i,   P(s_t+1 = j | s_t = i) = a_ij
      * Given its state, a bin's marks are independent Gaussians:
            b_i(x_t) = prod_k  N(x_tk; mu_ik, sigma_ik)
      * The bins come in independent regions, and each region starts its own chain from pi.
    Training (Baum-Welch, an EM algorithm) looks for the pi, A, mu, sigma under which the counts
    are most likely. Decoding then gives every bin a state.

THE ALGORITHM, AS A CALL GRAPH
    main                                    read the files, train, decode, write the files
     ├─ BaumWelch_EM                        repeat E-step + M-step until log L stops improving
     │   ├─ E_step                          per region, with the current parameters:
     │   │   ├─ emission_matrix             counts (T, M)        -> log_E (T, N)      log b_i(x_t)
     │   │   ├─ forward                     log_E, pi, A         -> log_alpha (T, N)  and log L
     │   │   ├─ backward                    log_E, A             -> log_beta (T, N)
     │   │   └─ state_log_posteriors        log_alpha, log_beta  -> log_gamma (T, N)  log P(s_t = i | x)
     │   └─ M_step                          posteriors + counts  -> new pi, A, mu, sigma
     │       ├─ transition_log_counts       expected i -> j transitions, rebuilt from gamma
     │       └─ (Gaussian update)           gamma-weighted mean and standard deviation of each mark
     ├─ viterbi                             the most likely state path
     └─ posterior_decoding                  the most likely state of each bin (one more E-step)

WHERE THE TIME GOES
    One training iteration on the K562 pilot regions (181,663 bins in one region, 8 states, 6 marks),
    both programs on the same machine; HMMChromSeg's split is from a perf profile with -p 1:

                    toy       HMMChromSeg
        forward     2.7 s     0.39 s     HMMChromSeg runs these two at the same time,
        backward    2.7 s     0.38 s     on two threads
        M-step      0.29 s    0.57 s
        emissions   0.05 s    0.25 s
        gamma       0.03 s    0.05 s
        total       5.8 s     1.14 s     (whole run / 137 iterations)

    Forward and backward are Python loops over the bins, because each step needs the one before:
    ~93% of the toy's time, and ~7x slower than the same loops in C++. Every other step is
    vectorised by NumPy, and beats HMMChromSeg's scalar loops, which call exp and log1p for each
    term. (With the count distributions of the real models, HMMChromSeg's M-step also runs
    numerical fits, ~47% of its run, and its emissions call lgamma for every bin, state and mark.)

DIFFERENCES FROM HMMChromSeg (see toy_vs_episegmix.md)
    Gaussian marks only and no DNA methylation; one thread; log 0 is -inf rather than NAN, and
    sums use log-sum-exp rather than pairwise lp::log_add, which only changes rounding.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass, field

# One thread: NumPy's OpenBLAS would start a thread per core when NumPy loads, and they spin for a
# while even though nothing here calls BLAS. This has to run before NumPy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402


# ===========================================================================
# 1. The model, and what the steps pass to each other
# ===========================================================================

E_PHASES = ("emission", "forward", "backward", "gamma")   # the E-step's phases, timed separately


@dataclass
class GaussianHMMParams:
    """theta = (pi, A, mu, sigma). sigma is a standard deviation, as in HMMChromSeg."""

    pi: np.ndarray      # (N,)    pi[i]   = P(s_0 = i)
    A: np.ndarray       # (N, N)  A[i, j] = P(s_t+1 = j | s_t = i)
    mu: np.ndarray      # (N, M)  mean of mark k in state i
    sigma: np.ndarray   # (N, M)  standard deviation of mark k in state i

    def copy(self) -> GaussianHMMParams:
        return GaussianHMMParams(self.pi.copy(), self.A.copy(), self.mu.copy(), self.sigma.copy())

    def validate(self) -> None:
        N = self.pi.shape[0]
        if self.A.shape != (N, N) or self.mu.ndim != 2 or self.mu.shape[0] != N or self.sigma.shape != self.mu.shape:
            raise ValueError(f"inconsistent shapes: pi {self.pi.shape}, A {self.A.shape}, "
                             f"mu {self.mu.shape}, sigma {self.sigma.shape}")
        for name, m in (("pi", self.pi), ("A", self.A)):
            if np.any(m < 0) or not np.allclose(m.sum(axis=-1), 1.0, atol=1e-8):
                raise ValueError(f"{name} must be non-negative with rows summing to 1")
        if np.any(self.sigma <= 0):
            raise ValueError("sigma must be > 0")


@dataclass
class RegionPosteriors:
    """What the E-step hands to the M-step for one region of T bins.

    Like HMMChromSeg it keeps gamma but not xi = P(s_t = i, s_t+1 = j | x): xi would be
    (T, N, N), and the M-step can rebuild it from these four arrays.
    """

    log_E: np.ndarray       # (T, N)  log b_i(x_t)
    log_alpha: np.ndarray   # (T, N)  log P(x_0..x_t, s_t = i)
    log_beta: np.ndarray    # (T, N)  log P(x_t+1..x_T-1 | s_t = i)
    log_gamma: np.ndarray   # (T, N)  log P(s_t = i | x)
    log_likelihood: float   # log P(x | theta) of the region


@dataclass
class EStepResult:
    regions: list[RegionPosteriors]
    log_likelihood: float                                          # sum over the regions
    phase_seconds: dict[str, float] = field(default_factory=dict)  # time of each E_PHASES entry


@dataclass
class TrainingResult:
    params: GaussianHMMParams                                    # from the last M-step
    log_likelihoods: list[float] = field(default_factory=list)  # one per iteration, before its M-step
    n_iterations: int = 0
    stop_reason: str = ""                                        # "converged", "max_iter", "decreased" or "nan"
    aic: float = float("nan")
    bic: float = float("nan")
    e_step_seconds: float = 0.0
    e_phase_seconds: dict[str, float] = field(default_factory=lambda: dict.fromkeys(E_PHASES, 0.0))
    m_step_seconds: float = 0.0


def region_bounds(starts, T: int) -> list[tuple[int, int]]:
    """[(start, end)] of every region, from the start indices of the regions file."""
    starts = [int(s) for s in starts]
    if not starts or starts[0] != 0:
        raise ValueError("regions must start at 0")
    if any(b <= a for a, b in zip(starts, starts[1:])):
        raise ValueError("regions must be strictly increasing")
    if starts[-1] >= T:
        raise ValueError("last starting index must be smaller than the number of bins")
    return list(zip(starts, starts[1:] + [T]))


# ===========================================================================
# 2. Log space
# ===========================================================================
# A region's probability is a product of hundreds of thousands of factors below 1, which
# underflows to 0 in floating point. So every probability is kept as its log: products become
# sums, and sums become log-sum-exp. log 0 = -inf marks an impossible event (HMMChromSeg uses NAN).

LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)

def log(p: np.ndarray) -> np.ndarray:
    """log(p), with log(0) = -inf and no warning."""
    with np.errstate(divide="ignore"):
        return np.log(p)


def logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    """log(sum(exp(a))) along `axis`, shifted by the max so exp can't overflow or underflow.

    HMMChromSeg's lp::log_add does the same two terms at a time. A slice that is all -inf
    (a sum of zero probabilities) gives -inf.
    """
    m = a.max(axis=axis, keepdims=True)
    m[~np.isfinite(m)] = 0.0
    with np.errstate(divide="ignore"):
        return np.log(np.exp(a - m).sum(axis=axis)) + np.squeeze(m, axis=axis)


# ===========================================================================
# 3. E-step: where each bin's state probably is, under the current parameters
#    BaumWelch_EM -> E_step -> emission_matrix -> forward, backward -> state_log_posteriors
#    Its EStepResult goes to M_step.
# ===========================================================================


def emission_matrix(X: np.ndarray, params: GaussianHMMParams) -> np.ndarray:
    """log_E[t, i] = log b_i(x_t) = sum_k log N(x_tk; mu_ik, sigma_ik)   (HMM::calculate_log_emission)

    The marks are independent within a state, so their log-densities add up. This is the only
    place where the counts enter the E-step: forward and backward only see log_E.
    Cost: T x N x M log-densities, vectorised over bins and states, one pass per mark: 0.05 s on K562.
    """
    log_E = np.zeros((X.shape[0], params.pi.shape[0]))
    for k in range(X.shape[1]):
        x, mu, sigma = X[:, k, None], params.mu[None, :, k], params.sigma[None, :, k]
        log_E += -np.log(sigma) - LOG_SQRT_2PI - 0.5 * ((x - mu) / sigma) ** 2   # Gaussian::log_pmf
    return log_E


def forward(log_E: np.ndarray, log_pi: np.ndarray, log_A: np.ndarray) -> tuple[np.ndarray, float]:
    """alpha_t(j) = P(x_0..x_t, s_t = j), from left to right   (HMM::forward)

        alpha_0(j)   = pi_j b_j(x_0)
        alpha_t(j)   = [sum_i alpha_t-1(i) a_ij] b_j(x_t)
        P(x | theta) = sum_j alpha_T-1(j)

    BOTTLENECK: every step needs the previous one, so the loop over the T bins stays in Python.
    Each step is only an (N, N) log-sum-exp, ~15 us, but that is 2.7 s for 181,663 bins.
    A region with probability 0 gives log L = NaN, as HMMChromSeg's lp::log_sum does.
    """
    T, N = log_E.shape
    log_alpha = np.empty((T, N))
    log_alpha[0] = log_pi + log_E[0]
    for t in range(1, T):
        log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0) + log_E[t]
    log_likelihood = float(logsumexp(log_alpha[-1], axis=0))
    return log_alpha, log_likelihood if log_likelihood > -np.inf else np.nan


def backward(log_E: np.ndarray, log_A: np.ndarray) -> np.ndarray:
    """beta_t(i) = P(x_t+1..x_T-1 | s_t = i), from right to left   (HMM::backward)

        beta_T-1(i) = 1
        beta_t(i)   = sum_j a_ij b_j(x_t+1) beta_t+1(j)

    BOTTLENECK: the same sequential loop as forward, 2.7 s for 181,663 bins. It doesn't need
    forward's result, so HMMChromSeg runs the two at the same time on two threads.
    """
    T, N = log_E.shape
    log_beta = np.empty((T, N))
    log_beta[-1] = 0.0
    for t in range(T - 2, -1, -1):
        log_beta[t] = logsumexp(log_A + (log_E[t + 1] + log_beta[t + 1])[None, :], axis=1)
    return log_beta


def state_log_posteriors(log_alpha: np.ndarray, log_beta: np.ndarray) -> np.ndarray:
    """gamma_t(i) = P(s_t = i | x) = alpha_t(i) beta_t(i) / sum_j alpha_t(j) beta_t(j)   (HMM::E_step)

    The denominator is P(x | theta) in every bin. Where it is 0 (a region with probability 0),
    gamma is 0, as HMMChromSeg's NAN arithmetic gives.
    """
    s = log_alpha + log_beta
    norm = logsumexp(s, axis=1)[:, None]
    with np.errstate(invalid="ignore"):
        log_gamma = s - norm
    log_gamma[np.isneginf(norm[:, 0])] = -np.inf
    return log_gamma


def E_step(X: np.ndarray, bounds: list[tuple[int, int]], params: GaussianHMMParams) -> EStepResult:
    """The four phases on every region, each one timed.

    The regions are independent: each runs its own chain from pi, and their log L add up.
    HMMChromSeg runs the regions in parallel; here they run one after another.
    """
    log_pi, log_A = log(params.pi), log(params.A)
    regions, seconds = [], dict.fromkeys(E_PHASES, 0.0)
    for a, b in bounds:

        t0 = time.perf_counter()
        log_E = emission_matrix(X[a:b], params)
        t1 = time.perf_counter()
        log_alpha, ll = forward(log_E, log_pi, log_A)
        t2 = time.perf_counter()
        log_beta = backward(log_E, log_A)
        t3 = time.perf_counter()
        log_gamma = state_log_posteriors(log_alpha, log_beta)
        t4 = time.perf_counter()

        for phase, s in zip(E_PHASES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            seconds[phase] += s
        regions.append(RegionPosteriors(log_E, log_alpha, log_beta, log_gamma, ll))


    return EStepResult(regions, float(sum(r.log_likelihood for r in regions)), seconds)


#! ===========================================================================
#! M-step: new parameters from the E-step's posteriors
#!    BaumWelch_EM -> M_step -> transition_log_counts (+ the Gaussian update)
#!    Its parameters go back to E_step for the next iteration.
#! ===========================================================================
#! Each parameter becomes an expected count or average under the posteriors: expected transitions
#! over expected visits for A, and gamma-weighted statistics of the counts for the Gaussians.

XI_CHUNK = 4096       # bins per block in transition_log_counts: at most (XI_CHUNK, N, N) in memory
PRUNE_BELOW = 1e-10   # new transition probabilities below this become exactly 0


def transition_log_counts(r: RegionPosteriors, log_A: np.ndarray) -> np.ndarray:
    """log sum_t xi_t(i, j), the expected number of i -> j transitions in one region.

    xi_t(i, j) = P(s_t = i, s_t+1 = j | x) is rebuilt from the E-step's arrays, as in HMM::M_step:
        xi_t(i, j) = gamma_t(i) a_ij b_j(x_t+1) beta_t+1(j) / beta_t(i)
    Storing it would take T x N x N numbers (93 MB on K562), so it is built block by block and
    summed in log space, which can't underflow to 0.
    Cost: T x N x N terms, vectorised in blocks: 0.11 s on K562. HMMChromSeg's scalar loop over the
    same terms, an exp and a log1p each, is its largest cost with Gaussian marks.
    """
    T, N = r.log_gamma.shape
    total = np.full((N, N), -np.inf)
    for t0 in range(0, T - 1, XI_CHUNK):
        t1 = min(t0 + XI_CHUNK, T - 1)
        log_g = r.log_gamma[t0:t1]
        with np.errstate(invalid="ignore"):          # gamma = 0 means xi = 0, even where beta is 0 too
            left = np.where(np.isneginf(log_g), -np.inf, log_g - r.log_beta[t0:t1])   # (c, N), over i
        right = r.log_E[t0 + 1:t1 + 1] + r.log_beta[t0 + 1:t1 + 1]                   # (c, N), over j
        total = np.logaddexp(total, logsumexp(left[:, :, None] + log_A[None] + right[:, None, :], axis=0))
    return total


def normalize_transition_matrix(pi: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rescale pi and each row of A to sum to 1; rows of zeros stay zero (HMM::normalize_transition_matrix)."""
    total = pi.sum()
    pi = pi / total if total > 0 else pi.copy()
    rows = A.sum(axis=1, keepdims=True)
    return pi, np.divide(A, rows, out=np.zeros_like(A), where=rows > 0)


def M_step(X: np.ndarray, post: EStepResult, params: GaussianHMMParams,
           update_init: bool = False) -> GaussianHMMParams:
    """New (pi, A, mu, sigma) from the posteriors of every region   (HMM::M_step)."""
    N = params.pi.shape[0]


    #? TRANSITIONS
    # Transitions: a'_ij = sum_t xi_t(i, j) / sum_t gamma_t(i), both over t < T-1 and pooled over
    # the regions, and divided in log space.
    log_A = log(params.A)
    log_num, log_den = np.full((N, N), -np.inf), np.full(N, -np.inf)
    for r in post.regions:
        log_num = np.logaddexp(log_num, transition_log_counts(r, log_A))
        if r.log_gamma.shape[0] > 1:
            log_den = np.logaddexp(log_den, logsumexp(r.log_gamma[:-1], axis=0))
    with np.errstate(invalid="ignore"):              # a state that is never left keeps a row of zeros
        new_log_A = np.where(np.isneginf(log_den)[:, None], -np.inf, log_num - log_den[:, None])


    #? PRUNING
    # Pruning: probabilities below 1e-10 become exactly 0, and then pi and the rows of A are
    # renormalised. A transition at 0 stays at 0 for good, since xi_t(i, j) is proportional to a_ij.
    log_bound = np.log(PRUNE_BELOW)
    pruned = new_log_A < log_bound                   # entries already at 0 count too, as in HMMChromSeg
    new_log_A[pruned] = -np.inf
    normalize = bool(pruned.any())
    pi = params.pi.copy()
    if update_init:                                  # pi'_i = mean of gamma_0(i) over the regions; HMMChromSeg never asks
        log_pi = logsumexp(np.array([r.log_gamma[0] for r in post.regions]), axis=0) - np.log(len(post.regions))
        low = log_pi < log_bound
        log_pi[low] = -np.inf
        normalize |= bool(low.any())
        pi = np.exp(log_pi)
    A = np.exp(new_log_A)
    if normalize:
        pi, A = normalize_transition_matrix(pi, A)


    #? IN THIS CASE WE HAVE A GAUSSIAN MODEL, SO WE CAN USE THE CLOSED FORMULA FOR THE M-STEP
    #? If you use other distributions, you need to compute this factor numerically, which is why HMMChromSeg's M-step takes ~47% of its run.
    # Emissions (Gaussian::update): each state's gamma-weighted mean and standard deviation of each
    # mark, over every bin, including each region's last bin, which A's denominator leaves out:
    #     mu'_ik    = sum_t gamma_t(i) x_tk / sum_t gamma_t(i)
    #     sigma'_ik = sqrt(sum_t gamma_t(i) (x_tk - mu'_ik)^2 / sum_t gamma_t(i))     (biased)
    # A Gaussian has this closed form: 0.15 s on K562, the larger half of this M-step
    gamma = np.exp(np.concatenate([r.log_gamma for r in post.regions]))   # (T, N), all regions
    occupancy = gamma.sum(axis=0)
    mu, sigma = params.mu.copy(), params.sigma.copy()
    for i in range(N):
        if occupancy[i] == 0.0:                      # gamma underflowed to 0 in every bin: keep the old emissions
            warnings.warn(f"Membership coefficient are zero for state {i + 1}")   # HMMChromSeg's message
            continue
        w = gamma[:, i, None]                        # elementwise sums, not @, which would start BLAS threads
        mu[i] = (w * X).sum(axis=0) / occupancy[i]
        new_sigma = np.sqrt((w * (X - mu[i]) ** 2).sum(axis=0) / occupancy[i])
        sigma[i] = np.where(new_sigma > 0, new_sigma, sigma[i])   # a variance of exactly 0 keeps the old sigma


    return GaussianHMMParams(pi, A, mu, sigma)


# ===========================================================================
# 5. Training loop: E-step, M-step, repeat   (HMM::train)
#    main -> BaumWelch_EM -> E_step -> M_step -> E_step -> ...
# ===========================================================================

def information_criteria(params: GaussianHMMParams, log_likelihood: float, total_bins: int) -> tuple[float, float]:
    """AIC and BIC as HMMChromSeg prints them, counting p = N^2 + N * 2M - 1 parameters."""
    N, M = params.mu.shape
    p = N ** 2 + N * 2 * M - 1
    return -2 * log_likelihood + 2 * p, -2 * log_likelihood + p * np.log(total_bins)


def BaumWelch_EM(X, init: GaussianHMMParams, starts=(0,), eps: float = 0.1, max_iter: int = 300,
                 update_init: bool = False, verbose: bool = False) -> TrainingResult:
    """Train theta on the regions of X.

    Each iteration runs E_step on theta_k, which also gives log L(theta_k), then always M_step,
    which gives theta_k+1. It then stops if max_iter is reached (0 = no limit), if log L went
    down, or unless log L changed by more than eps, so a NaN log L stops it too. The parameters
    returned come from the last M-step and were never scored. The defaults are HMMChromSeg's, and
    verbose prints HMMChromSeg's messages.
    """

    X = np.asarray(X)
    params = init.copy()
    params.validate()
    if X.ndim != 2 or X.shape[1] != params.mu.shape[1]:
        raise ValueError(f"X must have shape (T, {params.mu.shape[1]}), one column per mark")
    if not np.issubdtype(X.dtype, np.integer):
        raise ValueError("X must hold integer counts")
    bounds = region_bounds(starts, X.shape[0])
    result = TrainingResult(params=params)

    def say(message: str) -> None:
        if verbose:
            print(message, flush=True)

    ll = np.finfo(float).min    # std::numeric_limits<double>::lowest(): the first iteration never stops


    #? PERFOM MANY ITERATIONS TO FIND THE LOCAL MINIMA, EVERY ITERATION REPEAT THE E-STEP AND THEN THE M-STEP
    while True:
        result.n_iterations += 1
        prev = ll

        #? E-STEP
        #? -> forward, backward, emission_matrix, state_log_posteriors
        t0 = time.perf_counter()
        post = E_step(X, bounds, params)                 # posteriors under theta_k, and log L(theta_k)
        result.e_step_seconds += time.perf_counter() - t0
        for phase, s in post.phase_seconds.items():
            result.e_phase_seconds[phase] += s
        
        #? M-STEP
        #? -> transition_log_counts, Gaussian update
        t0 = time.perf_counter()
        params = M_step(X, post, params, update_init)    # theta_k+1
        result.m_step_seconds += time.perf_counter() - t0
        ll = post.log_likelihood
        result.log_likelihoods.append(ll)

        if max_iter > 0 and result.n_iterations == max_iter:
            result.stop_reason = "max_iter"
            break
        if ll < prev:   # EM can't lower log L in exact arithmetic, but HMMChromSeg stops even on rounding noise
            say("Training stopped: new likelihood smaller than old likelihood.")
            result.stop_reason = "decreased"
            break
        if result.n_iterations % 10 == 0:
            say(f"Performed iteration {result.n_iterations} with loglikelihood {ll:g}")
        if not abs(ll - prev) > eps:    # HMMChromSeg's do-while condition, false for NaN as well
            result.stop_reason = "nan" if np.isnan(ll) else "converged"
            break

    result.params = params
    result.aic, result.bic = information_criteria(params, ll, X.shape[0])
    say(f"Training successfully completed after {result.n_iterations} iterations with loglikelihood {ll:g}")
    say(f"AIC: {result.aic:g}")
    say(f"BIC: {result.bic:g}")

    return result


# ===========================================================================
# 6. Decoding: a state for every bin, with the trained parameters
#    main -> viterbi;  main -> posterior_decoding -> E_step
# ===========================================================================

def viterbi(X: np.ndarray, starts, params: GaussianHMMParams) -> tuple[list[float], np.ndarray]:

    log_pi, log_A = log(params.pi), log(params.A)
    path_log_probs, states = [], np.empty(X.shape[0], dtype=int)
    for a, b in region_bounds(starts, X.shape[0]):
        log_E = emission_matrix(X[a:b], params)
        T, N = log_E.shape
        trellis = np.empty((T, N))
        back = np.empty((T, N), dtype=int)
        trellis[0] = log_pi + log_E[0]
        for t in range(1, T):
            cand = trellis[t - 1][:, None] + log_A          # cand[i, j]: come from i into j
            back[t] = cand.argmax(axis=0)
            trellis[t] = cand[back[t], np.arange(N)] + log_E[t]
        s = int(trellis[-1].argmax())
        path_log_probs.append(float(trellis[-1, s]))
        for t in range(T - 1, -1, -1):
            states[a + t] = s
            s = back[t, s]
    return path_log_probs, states


def posterior_decoding(X: np.ndarray, starts, params: GaussianHMMParams) -> tuple[np.ndarray, np.ndarray]:

    post = E_step(X, region_bounds(starts, X.shape[0]), params)
    log_gamma = np.concatenate([r.log_alpha + r.log_beta - r.log_likelihood for r in post.regions])
    states = log_gamma.argmax(axis=1)
    return states, np.exp(log_gamma[np.arange(len(states)), states])


# ===========================================================================
# 7. Files, as HMMChromSeg reads and writes them   (HMM_io.cpp, matrix_reader.cpp)
# ===========================================================================

def _values(node) -> list:
    """A JSON array; boost writes an empty one as ""."""
    return [] if node == "" else list(node)


def read_model(path: str) -> tuple[GaussianHMMParams, list[str]]:
    """The model JSON: states, mark names, one {"distribution": "GA", "parameters": {mean, std}}
    per (state, mark), and optionally pi and A. Values may be numbers or strings. Missing pi or A
    start uniform, and a given A is renormalised together with pi (HMM::set_transitions).
    """
    with open(path) as f:
        try:
            root = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Wrong json format: {e}") from None
    for key in ("states", "marker", "emission"):
        if key not in root:
            raise ValueError(f"Missing <{key}> parameter.")
    N = int(root["states"])
    marks = [str(m) for m in _values(root["marker"])]
    if _values(root.get("coverage_marker", [])):
        raise NotImplementedError("Coverage markers (DNA methylation) are not supported by the toy.")

    rows = _values(root["emission"])
    if len(rows) != N:
        raise ValueError("Too many states." if len(rows) > N else "Not enough states in emission matrix.")
    mu, sigma = np.empty((N, len(marks))), np.empty((N, len(marks)))
    for i, row in enumerate(rows):
        cells = _values(row)
        if len(cells) != len(marks):
            raise ValueError("Distributions per state and number of markers must be the same.")
        for k, cell in enumerate(cells):
            if cell["distribution"] != "GA":
                raise NotImplementedError(f"The toy only implements Gaussian (GA) marks, not {cell['distribution']}.")
            par = cell["parameters"]
            if "mean" not in par or "std" not in par:
                raise ValueError("Gaussian distribution requires parameters <mean> and <std>.")
            mu[i, k], sigma[i, k] = float(par["mean"]), float(par["std"])
    if np.any(sigma <= 0):
        raise ValueError("The standard deviation of a Gaussian must be > 0.")

    pi = np.full(N, 1.0 / N)
    if "initial_state_distribution" in root:
        pi = np.array([float(v) for v in _values(root["initial_state_distribution"])])
        if pi.shape != (N,):
            raise ValueError("Initial state distribution has wrong dimensions.")
        pi[~(pi > 0)] = 0.0                          # HMMChromSeg takes log, and log of <= 0 means 0
    A = np.full((N, N), 1.0 / N)
    if "transition_matrix" in root:
        rows = [[float(v) for v in _values(row)] for row in _values(root["transition_matrix"])]
        if len(rows) != N or any(len(row) != N for row in rows):
            raise ValueError("Transition matrix must have shape states x states")
        A = np.array(rows)
        A[~(A > 0)] = 0.0
        pi, A = normalize_transition_matrix(pi, A)
    return GaussianHMMParams(pi, A, mu, sigma), marks


def _boost(x: float, probability: bool = False) -> str:
    """A double the way boost::property_tree writes it: a string with 17 significant digits.
    HMMChromSeg writes probabilities at or below 1e-300 as 0."""
    return "0" if probability and not x > 1e-300 else "%.17g" % x


def write_model(path: str, params: GaussianHMMParams, marks: list[str]) -> None:
    root = {
        "states": str(params.pi.shape[0]),
        "marker": marks,
        "coverage_marker": "",
        "emission": [[{"distribution": "GA", "parameters": {"mean": _boost(m), "std": _boost(s)}}
                      for m, s in zip(mu_row, sd_row)] for mu_row, sd_row in zip(params.mu, params.sigma)],
        "initial_state_distribution": [_boost(p, probability=True) for p in params.pi],
        "transition_matrix": [[_boost(a, probability=True) for a in row] for row in params.A],
    }
    with open(path, "w") as f:
        json.dump(root, f, indent=4)
        f.write("\n")


def read_counts(path: str) -> np.ndarray:
    """The count matrix: whitespace-separated integers, one row per bin, one column per mark, no header."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # np.loadtxt warns about an empty file, reported below
        try:
            X = np.loadtxt(path, dtype=np.int64, ndmin=2)
        except ValueError as e:
            raise ValueError(f"Error: the count matrix must hold integers, the same number in every row ({e}).") from None
    if X.size == 0:
        raise ValueError("Error: empty file.")
    return X


def read_regions(path: str, rows: int) -> list[int]:
    """The regions file: whitespace-separated start indices, sorted, the first 0, all below `rows`."""
    with open(path) as f:
        try:
            starts = [int(s) for s in f.read().split()]
        except ValueError:
            raise ValueError("Wrong region format: cannot be converted to int (must be whitespace separated).") from Nonetimed
    if not starts or starts[0] != 0:
        raise ValueError("Regions must start at 0.")
    if starts != sorted(starts):
        raise ValueError("Regions must be sorted.")
    if starts[-1] >= rows:
        raise ValueError("Last starting index must be smaller than the number of rows of the count matrix.")
    return starts


#! ===========================================================================
#! MAIN
#! read, train, decode, write   (main.cpp)
#! ============================================================================

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HMMChromSeg's command line, run by the Python toy.")
    parser.add_argument("-m", "--modelInput", required=True, help="starting model (JSON)")
    parser.add_argument("-c", "--countMatrix", required=True, help="count matrix")
    parser.add_argument("-x", "--methylationMatrix", default="", help="ignored: coverage markers aren't supported")
    parser.add_argument("-r", "--regions", default="", help="region start indices (default: one region)")
    parser.add_argument("-t", "--train", action="store_true", help="train before decoding")
    parser.add_argument("-i", "--maxIteration", type=int, default=300, help="maximum iterations (0: no limit)")
    parser.add_argument("-e", "--epsilon", type=float, default=0.1, help="stop when log L changes by at most this")
    parser.add_argument("-o", "--modelOutput", default="", help="write the trained model here")
    parser.add_argument("-v", "--viterbiPath", default="", help="write the Viterbi states here")
    parser.add_argument("-d", "--posteriorDecoding", default="", help="write the posterior decoding here")
    parser.add_argument("-p", "--threads", type=int, default=1, help="ignored: the toy runs in one thread")
    parser.add_argument("--timing", default="", help="toy only: write timings and per-iteration log L as JSON")
    args = parser.parse_args(argv)

    # HMMChromSeg prints "Membership coefficient are zero for state i" on stderr, every iteration.
    warnings.simplefilter("always")
    warnings.showwarning = lambda message, *_args, **_kwargs: print(message, file=sys.stderr)

    timing: dict = {}

    def TIMED(key: str, f, *f_args, **f_kwargs):
        t0 = time.perf_counter()
        out = f(*f_args, **f_kwargs)
        timing[key] = time.perf_counter() - t0
        return out

    try:
        t0 = time.perf_counter()
        params, marks = read_model(args.modelInput)
        X = read_counts(args.countMatrix)
        starts = read_regions(args.regions, len(X)) if args.regions else [0]
        timing["read_seconds"] = time.perf_counter() - t0



        #! EM-ALGORITHM, Training
        if args.train:
            res = TIMED("train_seconds", BaumWelch_EM, X, params, starts, eps=args.epsilon,
                        max_iter=args.maxIteration, verbose=True)
            params = res.params
            timing.update(n_iterations=res.n_iterations, stop_reason=res.stop_reason,
                          log_likelihoods=res.log_likelihoods, aic=res.aic, bic=res.bic,
                          e_step_seconds=res.e_step_seconds, e_phase_seconds=res.e_phase_seconds,
                          m_step_seconds=res.m_step_seconds)
            if args.modelOutput:
                TIMED("write_model_seconds", write_model, args.modelOutput, params, marks)


        #! Decoding
        #! #! VITERBI
        if args.viterbiPath:
            _, states = TIMED("viterbi_seconds", viterbi, X, starts, params)
            np.savetxt(args.viterbiPath, states + 1, fmt="%d")                   # one 1-based state per line

        #! #! POSTERIOR DECODING
        if args.posteriorDecoding:
            states, probs = TIMED("posterior_seconds", posterior_decoding, X, starts, params)
            with open(args.posteriorDecoding, "w") as f:                         # 1-based state, tab, posterior
                f.writelines(f"{s + 1}\t{p:g}\n" for s, p in zip(states, probs))


    except (OSError, ValueError, NotImplementedError) as e:
        print(e, file=sys.stderr)
        return -1

    if args.timing:

        with open(args.timing, "w") as f:
            json.dump(timing, f, indent=2)


    return 0


# ===========================================================================
# Synthetic data, for the tests and compare_hmmchromseg.py (not part of HMMChromSeg)
# ===========================================================================

def simulate(p: GaussianHMMParams, starts, T: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The model run forwards: states from the chain, then counts from each state's Gaussians
    (rounded and clipped at 0). Each region restarts from pi."""
    cum_A = p.A.cumsum(axis=1)
    N = p.pi.shape[0]
    u = rng.random(T)
    s = np.empty(T, dtype=int)
    for a, b in region_bounds(starts, T):
        s[a] = min(np.searchsorted(p.pi.cumsum(), u[a], side="right"), N - 1)
        for t in range(a + 1, b):
            s[t] = min(np.searchsorted(cum_A[s[t - 1]], u[t], side="right"), N - 1)
    X = np.rint(rng.normal(p.mu[s], p.sigma[s])).clip(min=0).astype(int)
    return s, X




#! ============================================================================
#! MAIN
#! ============================================================================

if __name__ == "__main__":
    sys.exit(main())
