"""Checks for hmmchromseg_toy.py.

Run with `python toy/test_hmmchromseg_toy.py` (or pytest, if installed).
The brute-force checks enumerate all N**T state paths, so they only use short regions.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import tempfile
import warnings
from pathlib import Path

import numpy as np

import hmmchromseg_toy as toy
from hmmchromseg_toy import (
    E_PHASES, PRUNE_BELOW, BaumWelch_EM, E_step, GaussianHMMParams, M_step, backward, emission_matrix, forward,
    information_criteria, normalize_transition_matrix, posterior_decoding, read_model, region_bounds, simulate,
    state_log_posteriors, transition_log_counts, viterbi, write_model,
)

# Two states, three marks, three regions.
TRUTH = GaussianHMMParams(pi=np.array([0.5, 0.5]),
                          A=np.array([[0.9, 0.1], [0.05, 0.95]]),
                          mu=np.array([[20.0, 15.0, 1.0], [1.0, 1.0, 12.0]]),
                          sigma=np.array([[5.0, 4.0, 1.0], [1.0, 1.0, 4.0]]))
STARTS, T_BINS = [0, 40, 70], 100


def random_params(rng: np.random.Generator, N: int, M: int) -> GaussianHMMParams:
    return GaussianHMMParams(rng.dirichlet(np.ones(N)), rng.dirichlet(np.ones(N), size=N),
                             rng.uniform(0, 10, (N, M)), rng.uniform(1, 4, (N, M)))


def brute_force(log_E: np.ndarray, p: GaussianHMMParams):
    """log P(x), gamma, sum_t xi_t and the best path of one region, by summing over every state path."""
    T, N = log_E.shape
    E = np.exp(log_E)
    P, gamma, xi = 0.0, np.zeros((T, N)), np.zeros((N, N))
    best, best_path = -1.0, None
    for path in itertools.product(range(N), repeat=T):
        prob = p.pi[path[0]] * E[0, path[0]]
        for t in range(1, T):
            prob *= p.A[path[t - 1], path[t]] * E[t, path[t]]
        P += prob
        for t in range(T):
            gamma[t, path[t]] += prob
        for t in range(T - 1):
            xi[path[t], path[t + 1]] += prob
        if prob > best:
            best, best_path = prob, path
    return np.log(P), gamma / P, xi / P, np.log(best), np.array(best_path)


def test_emission_is_product_over_marks():
    rng = np.random.default_rng(0)
    p = random_params(rng, N=3, M=4)
    X = rng.integers(0, 12, size=(7, 4))
    expected = np.zeros((7, 3))
    for t in range(7):
        for i in range(3):
            for k in range(4):
                mu, sd = p.mu[i, k], p.sigma[i, k]
                expected[t, i] += np.log(np.exp(-0.5 * ((X[t, k] - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)))
    assert np.allclose(emission_matrix(X, p), expected, rtol=1e-12)


def test_matches_brute_force_per_region():
    rng = np.random.default_rng(1)
    for _ in range(3):
        p = random_params(rng, N=3, M=2)
        X = rng.integers(0, 10, size=(11, 2))
        post = E_step(X, region_bounds([0, 5, 6], 11), p)    # includes a one-bin region
        total = 0.0
        for r in post.regions:
            ll, gamma, xi, _, _ = brute_force(r.log_E, p)
            total += ll
            assert np.isclose(r.log_likelihood, ll, rtol=1e-12)
            assert np.allclose(np.exp(r.log_gamma), gamma, atol=1e-12)
            assert np.allclose(np.exp(transition_log_counts(r, np.log(p.A))), xi, atol=1e-12)
        assert np.isclose(post.log_likelihood, total, rtol=1e-12)


def test_xi_rebuilt_from_gamma_matches_full_xi():
    # Long region, several XI_CHUNK blocks: xi rebuilt from gamma must sum to the full textbook xi.
    rng = np.random.default_rng(2)
    p = random_params(rng, N=4, M=3)
    _, X = simulate(p, [0], 10_000, rng)
    r = E_step(X, [(0, 10_000)], p).regions[0]
    log_A = np.log(p.A)
    xi = np.exp(r.log_alpha[:-1, :, None] + log_A[None] + (r.log_E[1:] + r.log_beta[1:])[:, None, :]
                - r.log_likelihood)
    assert np.allclose(np.exp(transition_log_counts(r, log_A)), xi.sum(axis=0), rtol=1e-9)
    assert r.log_likelihood < -745             # would underflow outside log space


def test_m_step_transitions_pool_regions():
    rng = np.random.default_rng(3)
    p = random_params(rng, N=2, M=2)
    X = rng.integers(0, 10, size=(9, 2))
    post = E_step(X, region_bounds([0, 4], 9), p)
    num, den = np.zeros((2, 2)), np.zeros(2)
    for r in post.regions:
        _, gamma, xi, _, _ = brute_force(r.log_E, p)
        num += xi
        den += gamma[:-1].sum(axis=0)
    new = M_step(X, post, p, update_init=False)
    assert np.allclose(new.A, num / den[:, None], atol=1e-12)
    assert np.allclose(new.A.sum(axis=1), 1.0)
    assert np.array_equal(new.pi, p.pi)
    with_pi = M_step(X, post, p, update_init=True)
    assert np.allclose(with_pi.pi, np.mean([np.exp(r.log_gamma[0]) for r in post.regions], axis=0))


def test_m_step_gaussian_update():
    # gamma-weighted mean and biased standard deviation over every bin, the last bin of each region included.
    rng = np.random.default_rng(4)
    p = random_params(rng, N=3, M=2)
    X = rng.integers(0, 10, size=(10, 2))
    post = E_step(X, region_bounds([0, 4, 7], 10), p)
    gamma = np.concatenate([brute_force(r.log_E, p)[1] for r in post.regions])
    new = M_step(X, post, p)
    for i in range(3):
        w = gamma[:, i]
        mu = (w[:, None] * X).sum(axis=0) / w.sum()
        sd = np.sqrt((w[:, None] * (X - mu) ** 2).sum(axis=0) / w.sum())
        assert np.allclose(new.mu[i], mu, rtol=1e-10) and np.allclose(new.sigma[i], sd, rtol=1e-10)


def test_m_step_keeps_sigma_when_the_new_one_is_zero():
    # First mark all zero: mean and variance are exactly 0. (A constant non-zero mark can leave a
    # variance of ~1e-31 from rounding the mean, and then sigma collapses to ~1e-16, in HMMChromSeg too.)
    rng = np.random.default_rng(5)
    p = random_params(rng, N=2, M=2)
    X = np.column_stack([np.zeros(12, dtype=int), rng.integers(0, 10, size=12)])
    new = M_step(X, E_step(X, [(0, 12)], p), p)
    assert np.array_equal(new.mu[:, 0], np.zeros(2))
    assert np.array_equal(new.sigma[:, 0], p.sigma[:, 0])
    assert np.all(new.sigma[:, 1] != p.sigma[:, 1])


def test_m_step_prunes_tiny_transitions_and_renormalises():
    rng = np.random.default_rng(6)
    p = random_params(rng, N=3, M=2)
    p.A = np.array([[1 - 1e-14, 1e-14, 0.0],      # a_01 tiny: its re-estimate stays below 1e-10
                    [0.3, 0.4, 0.3],
                    [0.2, 0.2, 0.6]])
    X = rng.integers(0, 10, size=(30, 2))
    post = E_step(X, [(0, 30)], p)
    new = M_step(X, post, p)
    assert new.A[0, 1] == 0.0 and new.A[0, 2] == 0.0
    assert np.allclose(new.A.sum(axis=1), 1.0, atol=1e-15) and np.isclose(new.pi.sum(), 1.0, atol=1e-15)
    # Without pruning the ratio would have been tiny but positive.
    log_counts = transition_log_counts(post.regions[0], toy.log(p.A))
    assert 0 < np.exp(log_counts[0, 1]) / np.exp(log_counts[0]).sum() < PRUNE_BELOW


def test_normalize_transition_matrix_keeps_zero_rows():
    pi, A = normalize_transition_matrix(np.array([0.2, 0.2]), np.array([[0.5, 1.5], [0.0, 0.0]]))
    assert np.allclose(pi, [0.5, 0.5]) and np.allclose(A, [[0.25, 0.75], [0.0, 0.0]])


def test_state_with_zero_gamma_keeps_emissions_and_a_finite_row():
    # State 3 sits at 1000, far from every count: its gamma underflows to exactly 0 in linear space.
    rng = np.random.default_rng(7)
    p = random_params(rng, N=3, M=2)
    p.mu[2], p.sigma[2] = 1000.0, 1.0
    _, X = simulate(random_params(rng, N=2, M=2), [0, 50], 100, rng)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = BaumWelch_EM(X, p, [0, 50], eps=0.0, max_iter=3)
    assert {str(w.message) for w in caught} == {"Membership coefficient are zero for state 3"}
    assert np.array_equal(res.params.mu[2], p.mu[2]) and np.array_equal(res.params.sigma[2], p.sigma[2])
    assert np.all(np.isfinite(res.params.A)) and np.allclose(res.params.A.sum(axis=1), 1.0)
    assert np.all(res.params.A[:2, 2] == 0.0)                 # transitions into it are pruned
    assert np.all(np.isfinite(res.log_likelihoods))


def test_zero_probability_region_gives_nan_and_zero_gamma():
    log_E = np.zeros((4, 2))
    log_pi = np.array([0.0, -np.inf])                         # start in state 0 ...
    log_A = np.array([[-np.inf, -np.inf], [0.0, -np.inf]])    # ... which nothing can follow
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        log_alpha, ll = forward(log_E, log_pi, log_A)
        log_gamma = state_log_posteriors(log_alpha, backward(log_E, log_A))
    assert np.isnan(ll)
    assert np.all(np.isneginf(log_gamma))


def test_nan_log_likelihood_stops_training():
    rng = np.random.default_rng(8)
    _, X = simulate(TRUTH, STARTS, T_BINS, rng)
    real, calls = toy.E_step, []

    def e_step_nan_on_second_call(*args):
        post = real(*args)
        calls.append(1)
        if len(calls) == 2:
            post.log_likelihood = np.nan
        return post

    toy.E_step = e_step_nan_on_second_call
    try:
        res = BaumWelch_EM(X, TRUTH, STARTS, eps=0.0, max_iter=50)
    finally:
        toy.E_step = real
    assert res.stop_reason == "nan" and res.n_iterations == 2


def test_training_loop_order_and_stopping():
    rng = np.random.default_rng(9)
    _, X = simulate(TRUTH, STARTS, T_BINS, rng)
    init = GaussianHMMParams(np.full(2, 0.5), np.full((2, 2), 0.5), TRUTH.mu.copy(), TRUTH.sigma.copy())

    # Only 3 iterations: this fit settles within a few iterations, and the strict "decreased"
    # check (as in HMMChromSeg) would then fire on a rounding drop.
    res = BaumWelch_EM(X, init, STARTS, eps=0.0, max_iter=3)
    assert res.stop_reason == "max_iter" and res.n_iterations == 3 and len(res.log_likelihoods) == 3
    # E then M every iteration: the last recorded log L belongs to the params *before* the last M-step.
    before_last = BaumWelch_EM(X, init, STARTS, eps=0.0, max_iter=2).params
    assert np.isclose(res.log_likelihoods[-1], E_step(X, region_bounds(STARTS, T_BINS), before_last).log_likelihood)
    assert np.all(np.diff(res.log_likelihoods) >= -1e-9)

    res = BaumWelch_EM(X, init, STARTS, eps=1e-3, max_iter=0)
    assert res.stop_reason == "converged" and abs(res.log_likelihoods[-1] - res.log_likelihoods[-2]) <= 1e-3


def test_stops_when_likelihood_decreases():
    # Force a decrease with an M-step that moves the transitions away from the optimum.
    rng = np.random.default_rng(10)
    _, X = simulate(TRUTH, STARTS, T_BINS, rng)
    real = toy.M_step
    toy.M_step = lambda X, post, p, update_init: GaussianHMMParams(p.pi, np.full((2, 2), 0.5), p.mu, p.sigma) \
        if np.allclose(p.A, TRUTH.A) else real(X, post, p, update_init)
    try:
        res = BaumWelch_EM(X, TRUTH, STARTS, eps=0.0, max_iter=50)
    finally:
        toy.M_step = real
    assert res.stop_reason == "decreased"
    assert res.log_likelihoods[-1] < res.log_likelihoods[-2]


def test_rejects_non_integer_counts():
    try:
        BaumWelch_EM(np.full((5, 3), 1.5), TRUTH)
    except ValueError:
        return
    raise AssertionError("accepted non-integer counts")


def test_e_step_phase_timings():
    rng = np.random.default_rng(11)
    _, X = simulate(TRUTH, STARTS, T_BINS, rng)
    post = E_step(X, region_bounds(STARTS, T_BINS), TRUTH)
    assert tuple(post.phase_seconds) == E_PHASES and all(s > 0 for s in post.phase_seconds.values())
    res = BaumWelch_EM(X, TRUTH, STARTS, eps=0.0, max_iter=3)
    assert tuple(res.e_phase_seconds) == E_PHASES and all(s > 0 for s in res.e_phase_seconds.values())
    assert sum(res.e_phase_seconds.values()) <= res.e_step_seconds


def test_information_criteria():
    p = random_params(np.random.default_rng(12), N=8, M=6)
    aic, bic = information_criteria(p, -1000.0, 500)
    k = 8 ** 2 + 8 * 12 - 1
    assert np.isclose(aic, 2000 + 2 * k) and np.isclose(bic, 2000 + k * np.log(500))


def test_viterbi_and_posterior_decoding():
    rng = np.random.default_rng(13)
    p = random_params(rng, N=3, M=2)
    X = rng.integers(0, 10, size=(10, 2))
    starts = [0, 6]
    log_probs, states = viterbi(X, starts, p)
    post_states, post_probs = posterior_decoding(X, starts, p)
    for (a, b), lp in zip(region_bounds(starts, 10), log_probs):
        _, gamma, _, best_lp, best_path = brute_force(emission_matrix(X[a:b], p), p)
        assert np.isclose(lp, best_lp, rtol=1e-12)
        assert np.array_equal(states[a:b], best_path)
        assert np.array_equal(post_states[a:b], gamma.argmax(axis=1))
        assert np.allclose(post_probs[a:b], gamma.max(axis=1), atol=1e-12)


def test_region_validation():
    for bad in ([1, 5], [0, 5, 5], [0, 10]):
        try:
            region_bounds(bad, 10)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    assert region_bounds([0, 3], 10) == [(0, 3), (3, 10)]


def test_model_file_round_trip():
    p = random_params(np.random.default_rng(14), N=3, M=2)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "model.json"
        write_model(path, p, ["a", "b"])
        raw = json.loads(path.read_text())
        q, marks = read_model(path)
    assert raw["states"] == "3" and raw["coverage_marker"] == "" and isinstance(raw["transition_matrix"][0][0], str)
    assert marks == ["a", "b"]
    for name in ("mu", "sigma"):
        assert np.array_equal(getattr(q, name), getattr(p, name))     # 17 digits round-trip exactly
    assert np.allclose(q.pi, p.pi, rtol=1e-15) and np.allclose(q.A, p.A, rtol=1e-15)


def test_read_model_defaults_and_renormalisation():
    emission = [[{"distribution": "GA", "parameters": {"mean": 1.0, "std": 2.0}}]] * 2
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "model.json"
        path.write_text(json.dumps({"states": 2, "marker": ["a"], "coverage_marker": [], "emission": emission}))
        p, _ = read_model(path)
        assert np.allclose(p.pi, 0.5) and np.allclose(p.A, 0.5)        # uniform, as init_HMM.py's files need
        path.write_text(json.dumps({"states": 2, "marker": ["a"], "emission": emission,
                                    "initial_state_distribution": [1.0, 3.0],
                                    "transition_matrix": [[1.0, 1.0], [0.0, 2.0]]}))
        p, _ = read_model(path)
        assert np.allclose(p.pi, [0.25, 0.75]) and np.allclose(p.A, [[0.5, 0.5], [0.0, 1.0]])


def test_command_line_end_to_end():
    rng = np.random.default_rng(15)
    _, X = simulate(TRUTH, STARTS, T_BINS, rng)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        write_model(d / "init.json", TRUTH, ["m1", "m2", "m3"])
        np.savetxt(d / "counts.txt", X, fmt="%d", delimiter="\t")
        (d / "regions.txt").write_text(" ".join(map(str, STARTS)) + "\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = toy.main(["-t", "-m", str(d / "init.json"), "-c", str(d / "counts.txt"), "-r", str(d / "regions.txt"),
                             "-i", "5", "-o", str(d / "final.json"), "-v", str(d / "viterbi.txt"),
                             "-d", str(d / "posterior.txt"), "--timing", str(d / "timing.json")])
        assert code == 0
        assert out.getvalue().splitlines()[-3].startswith("Training successfully completed after")
        trained, _ = read_model(d / "final.json")
        _, states = viterbi(X, STARTS, trained)
        assert np.array_equal(np.loadtxt(d / "viterbi.txt", dtype=int), states + 1)   # 1-based in the file
        assert np.loadtxt(d / "posterior.txt").shape == (T_BINS, 2)
        assert set(json.loads((d / "timing.json").read_text())["e_phase_seconds"]) == set(E_PHASES)


if __name__ == "__main__":
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
