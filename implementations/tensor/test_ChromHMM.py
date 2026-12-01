# Checks that the tensor forward-backward (implementations/tensor/ChromHMM.py), as NumPy operations and as loops compiled with
# numba, gives the port's results (implementations/port/ChromHMM.py) up to rounding: log-likelihood, forward variables,
# posteriors, posterior sums per observation combination and expected transitions. Also checks the multicore
# training (LearnModel -p) against the single-thread one.
# Run from the repository root:   python3 -m pytest implementations/tensor/test_ChromHMM.py
# The tests on real data read the binary files of a pipeline run (out/<variant>/<version>/binary, run_pipeline.sh).

import copy
import glob
import importlib.util
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, szfile):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, szfile))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


port = load('port', '../port/ChromHMM.py')
tensor = load('tensor', 'ChromHMM.py')
numba = pytest.importorskip('numba')
tensor.jitCompile()
# the two tensor versions: NumPy operations, and the loop kernels compiled with numba
BACKENDS = {'numpy': tensor.forwardBackward, 'numba': tensor.forwardBackwardJit}


def compare(portForwardBackward, tensorForwardBackward, obs, values, notmissing, emissionprobs, probinit,
            transitionprobs, nmaxrun):
    numtime, numstates, numcombo = len(obs), len(probinit), len(values)

    alpha, gamma = np.zeros((numtime, numstates)), np.zeros((numtime, numstates))
    gammaObservedSum, sxi = np.zeros((numcombo, numstates)), np.zeros((numstates, numstates))
    dloglike = portForwardBackward(obs, values, notmissing, emissionprobs, probinit, transitionprobs,
                                   alpha, np.zeros(numtime), gamma, gammaObservedSum, sxi, 0.0)

    talpha, tbeta, tgamma = np.zeros((numtime, numstates)), np.zeros((numtime, numstates)), np.zeros((numtime, numstates))
    tgammaObservedSum, tsxi = np.zeros((numcombo, numstates)), np.zeros((numstates, numstates))
    tdloglike = tensorForwardBackward(obs, tensor.makeRuns(obs, nmaxrun),
                                      tensor.emissionProducts(values, notmissing, emissionprobs),
                                      probinit, transitionprobs, talpha, tbeta, tgamma, tgammaObservedSum, tsxi)

    # the port adds one log per bin: on 300k bins its sum drifts by up to ~1e-6 (5e-12 relative) from the exact sum
    np.testing.assert_allclose(tdloglike, dloglike, rtol=1e-10)
    if tensorForwardBackward is BACKENDS['numpy']:
        # (the compiled version keeps alpha at run boundaries only)
        np.testing.assert_allclose(talpha, alpha, rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(tgamma, gamma, rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(tgammaObservedSum, gammaObservedSum, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(tsxi, sxi, rtol=1e-11, atol=1e-11)


def randomModel(rng, numstates, nummarks, nzerotransitions):
    probinit = rng.random(numstates)
    transitionprobs = rng.random((numstates, numstates))
    # eliminated transitions are exact zeros, never on the diagonal
    nfrom, nto = rng.integers(numstates, size=(2, nzerotransitions))
    transitionprobs[nfrom[nfrom != nto], nto[nfrom != nto]] = 0
    emissionprobs = rng.random((numstates, nummarks, 2))
    return (probinit / probinit.sum(), transitionprobs / transitionprobs.sum(axis=1)[:, None],
            emissionprobs / emissionprobs.sum(axis=2)[:, :, None])


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('numstates, nummarks, numtime, nmaxrun, nzerotransitions', [
    (2, 1, 1, 4, 0),          # a single bin: no runs
    (3, 1, 2, 4, 0),          # a single run of one bin
    (8, 1, 3000, 16, 10),     # one mark, long runs split at 16
    (5, 3, 2000, 7, 5),       # several marks with missing values
    (8, 2, 500, 1024, 20),    # runs shorter than nmaxrun, many eliminated transitions
])
def test_synthetic(backend, numstates, nummarks, numtime, nmaxrun, nzerotransitions):
    rng = np.random.default_rng(numstates * 1000 + numtime)
    # runs of rows of 0/1/2 (2 = missing mark) with geometric lengths, mean 20 bins
    rows = rng.choice(3, size=(numtime, nummarks), p=[0.6, 0.3, 0.1])
    seq = np.repeat(rows, rng.geometric(1 / 20, size=numtime), axis=0)[:numtime]
    combos, obs = np.unique(seq, axis=0, return_inverse=True)
    probinit, transitionprobs, emissionprobs = randomModel(rng, numstates, nummarks, nzerotransitions)
    compare(port.forwardBackward, BACKENDS[backend], obs.ravel().astype(np.int64), combos == 1, combos != 2,
            emissionprobs, probinit, transitionprobs, nmaxrun)


@pytest.mark.parametrize('backend', BACKENDS)
def test_epsilon_emissions(backend):
    # combination (1, 1) has probability 1e-400 in every state, so both versions replace it by EPSILONEMISSIONS
    rng = np.random.default_rng(1)
    probinit, transitionprobs, emissionprobs = randomModel(rng, 4, 2, 3)
    emissionprobs[:, :, 1] = 1e-200
    emissionprobs[:, :, 0] = 1 - 1e-200
    combos = np.array([[0, 0], [1, 1], [0, 1]])
    obs = np.repeat([0, 1, 0, 2, 1, 1, 0], [5, 3, 40, 2, 7, 1, 9]).astype(np.int64)
    compare(port.forwardBackward, BACKENDS[backend], obs, combos == 1, combos != 2, emissionprobs, probinit,
            transitionprobs, 8)


@pytest.mark.parametrize('backend', BACKENDS)
def test_chromosome(backend):
    # chr21 of the H3K4me3 binary files, with the random starting parameters of LearnModel (seed 999)
    szinputdir = (sorted(glob.glob(os.path.join(HERE, '../../out/*/*/binary'))) or [''])[0]
    if not os.path.isdir(szinputdir):
        pytest.skip('run run_pipeline.sh first')
    theHMM = tensor.ChromHMM(szinputdir, None, numstates=8, nseed=999)
    theHMM.randomlyInitializeParams()
    nseq = theHMM.chromSeq.index('chr21')
    compare(numba.njit(error_model='numpy')(port.forwardBackward), BACKENDS[backend],
            theHMM.traindataObservedIndex[nseq], theHMM.traindataObservedValues, theHMM.traindataNotMissing,
            theHMM.emissionprobs, theHMM.probinit, theHMM.transitionprobs,
            tensor.NMAXRUN if backend == 'numpy' else tensor.NMAXRUNJIT)


@pytest.fixture(scope='module')
def binaryHMM():
    # the H3K4me3 binary files, read once; LearnModel's seed (999) also fixes the order of the chromosomes
    szinputdir = (sorted(glob.glob(os.path.join(HERE, '../../out/*/*/binary'))) or [''])[0]
    if not os.path.isdir(szinputdir):
        pytest.skip('run run_pipeline.sh first')
    return tensor.ChromHMM(szinputdir, None, numstates=8, nseed=999)


@pytest.mark.parametrize('backend', BACKENDS)
def test_parallel_training(backend, binaryHMM, tmp_path, monkeypatch):
    # -p: standard Baum-Welch, one chromosome per thread. After one iteration the parameters equal those of the
    # incremental EM (both run every chromosome with the starting parameters, then one M-step). Each chromosome
    # keeps its own expected counts, summed in a fixed order, so the model does not depend on the thread count.
    monkeypatch.setattr(tensor, 'forwardBackward', BACKENDS[backend])

    def train(nmaxprocessors, nmaxiterations):
        theHMM = copy.deepcopy(binaryHMM)
        theHMM.szoutputdir, theHMM.nmaxiterations = str(tmp_path), nmaxiterations
        theHMM.nmaxprocessors, theHMM.bprintimage = nmaxprocessors, False
        theHMM.buildModel()
        return [theHMM.dloglike, theHMM.probinit, theHMM.transitionprobs, theHMM.emissionprobs]

    for incremental, parallel in zip(train(None, 1), train(4, 1)):
        np.testing.assert_array_equal(parallel, incremental)
    for onethread, fourthreads in zip(train(1, 3), train(4, 3)):
        np.testing.assert_array_equal(fourthreads, onethread)
