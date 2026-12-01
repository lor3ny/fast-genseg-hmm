# bench_estep.py - times one E-step (forward-backward on every chromosome, with LearnModel's starting
# parameters, seed 999) for the port (implementations/port/ChromHMM.py) and the tensor version (implementations/tensor/ChromHMM.py) on 1, 2
# and 4 threads, and checks that they give the same log-likelihood and expected counts. With more than one
# thread the chromosomes run in parallel, one per thread, as in LearnModel -p (Java's multicore scheme).
#
# Run from the repository root, after run_pipeline.sh (it reads the binary files of out/<variant>/<version>/binary):
#   python3 benchmarks/bench_estep.py                  port compiled with numba, tensor as NumPy and with numba
#   python3 benchmarks/bench_estep.py --port-python    also the port as plain Python, on one thread (about a minute)
# For steady timings give each thread its own fast core:  taskset -c 0-3 python3 benchmarks/bench_estep.py

import concurrent.futures
import functools
import glob
import importlib.util
import os
import sys
import time

import numba
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
THREADS = (1, 2, 4)
NREPEAT = 7    # timed E-steps per version and thread count (the best is reported), after one untimed run


def load(name, szfile):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, szfile))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


port = load('port', '../implementations/port/ChromHMM.py')
tensor = load('tensor', '../implementations/tensor/ChromHMM.py')
tensor.jitCompile()
# the port's options, plus nogil as the tensor kernels, so that threads run it at the same time
portForwardBackwardJit = numba.njit(error_model='numpy', nogil=True)(port.forwardBackward)

theHMM = tensor.ChromHMM(sorted(glob.glob(os.path.join(HERE, '../out/*/*/binary')))[0], None, numstates=8, nseed=999)
theHMM.randomlyInitializeParams()
observed = theHMM.traindataObservedIndex
values, notmissing = theHMM.traindataObservedValues, theHMM.traindataNotMissing
numseq, numstates, numcombo = len(observed), theHMM.numstates, len(values)
runs = [tensor.makeRuns(obs, tensor.NMAXRUN) for obs in observed]
runsjit = [tensor.makeRuns(obs, tensor.NMAXRUNJIT) for obs in observed]

# buffers and expected counts of each chromosome, allocated once
alpha, beta, gamma = ([np.zeros((len(obs), numstates)) for obs in observed] for _ in range(3))
scale = [np.zeros(len(obs)) for obs in observed]
gammaObservedSum, sxi = np.zeros((numseq, numcombo, numstates)), np.zeros((numseq, numstates, numstates))


def portChromosome(forwardBackward, nseq):
    gammaObservedSum[nseq], sxi[nseq] = 0, 0
    return forwardBackward(observed[nseq], values, notmissing, theHMM.emissionprobs, theHMM.probinit,
                           theHMM.transitionprobs, alpha[nseq], scale[nseq], gamma[nseq], gammaObservedSum[nseq],
                           sxi[nseq], 0.0)


def tensorChromosome(forwardBackward, runs, nseq):
    gammaObservedSum[nseq], sxi[nseq] = 0, 0
    emissionproducts = tensor.emissionProducts(values, notmissing, theHMM.emissionprobs)
    return forwardBackward(observed[nseq], runs[nseq], emissionproducts, theHMM.probinit, theHMM.transitionprobs,
                           alpha[nseq], beta[nseq], gamma[nseq], gammaObservedSum[nseq], sxi[nseq])


def estep(chromosome, threads):
    # every chromosome (on the threads if any), then the sums over the chromosomes in a fixed order
    dloglikes = map(chromosome, range(numseq)) if threads is None else threads.map(chromosome, range(numseq))
    dloglike = 0.0
    for dloglikeseq in list(dloglikes):
        dloglike += dloglikeseq
    return dloglike, gammaObservedSum.sum(axis=0), sxi.sum(axis=0)


versions = [('port, numba', functools.partial(portChromosome, portForwardBackwardJit)),
            ('tensor, NumPy', functools.partial(tensorChromosome, tensor.forwardBackward, runs)),
            ('tensor, numba', functools.partial(tensorChromosome, tensor.forwardBackwardJit, runsjit))]
runsettings = [(szname, chromosome, nthreads, NREPEAT) for szname, chromosome in versions for nthreads in THREADS]
if '--port-python' in sys.argv[1:]:
    runsettings.insert(0, ('port, plain Python', functools.partial(portChromosome, port.forwardBackward), 1, 1))

print('%d bins in %d chromosomes, %d states; %d runs with D = %d, %d runs with D = %d' % (
    sum(len(obs) for obs in observed), numseq, numstates, sum(len(run[0]) for run in runs), tensor.NMAXRUN,
    sum(len(run[0]) for run in runsjit), tensor.NMAXRUNJIT))
results = []
for szname, chromosome, nthreads, nrepeat in runsettings:
    threads = None if nthreads == 1 else concurrent.futures.ThreadPoolExecutor(nthreads)
    if nrepeat > 1:
        estep(chromosome, threads)    # untimed: compiles the numba code and starts the threads
    times = []
    for _ in range(nrepeat):
        t0 = time.perf_counter()
        result = estep(chromosome, threads)
        times.append(time.perf_counter() - t0)
    results.append((szname, nthreads, result, min(times)))
    if threads is not None:
        threads.shutdown()

# vs port numba: speedup over the port compiled with numba on one thread; scaling: over the same version on one
# thread. Differences relative to the port compiled with numba on one thread, the largest over the expected counts.
(dloglike, sumObserved, sumxi), dportjit = next((r[2], r[3]) for r in results if r[:2] == ('port, numba', 1))
onethread = {r[0]: r[3] for r in results if r[1] == 1}
print('%-20s %7s %11s %14s %10s %18s %16s' % ('version', 'threads', 'E-step (s)', 'vs port numba', 'scaling',
                                              'log-lik. rel diff', 'counts rel diff'))
for szname, nthreads, (tdloglike, tsumObserved, tsumxi), dtime in results:
    dcounts = max(np.abs(tsumObserved - sumObserved).max() / np.abs(sumObserved).max(),
                  np.abs(tsumxi - sumxi).max() / np.abs(sumxi).max())
    print('%-20s %7d %11.4f %13.2fx %9.2fx %18.1e %16.1e' % (szname, nthreads, dtime, dportjit / dtime,
                                                           onethread[szname] / dtime,
                                                           abs(tdloglike - dloglike) / abs(dloglike), dcounts))
