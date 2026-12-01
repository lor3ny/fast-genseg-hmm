# bench_learnmodel.py - times LearnModel end to end (the whole command: start-up, loading the binary files, every
# EM iteration and the files it rewrites) for the Java ChromHMM (as released, and with the tensor forward-backward
# of implementations/tensor-java/), the Python port and the tensor ChromHMM, over thread counts (-p), numbers of chromosomes and
# numbers of states, with and without the images. Each run adds one row to a CSV file, from which
# benchmarks/plot_learnmodel.py draws the line plots.
#
# Run from the repository root, after run_pipeline.sh (for out/no-images/java/binary) and implementations/tensor-java/build.sh:
#   python3 benchmarks/bench_learnmodel.py binarydir workdir results.csv
# for example
#   python3 benchmarks/bench_learnmodel.py out/no-images/java/binary /tmp/bench_learnmodel benchmarks/results/learnmodel.csv
# A run already in results.csv (same machine, program and settings) is skipped: an interrupted benchmark resumes
# where it stopped, and after a change to the lists below only the new runs are made. workdir receives the binary
# directories with the first 1, 2, ... chromosomes (links to binarydir), and the model and log of every run.
#
# Every run has the settings of run_pipeline.sh (-init random, seed 999, -nobed) except the stopping rule:
# Java and the tensor versions get -d CONVERGEDELTA, by default -1, so they always run the 200 iterations and runs of
# every size do the same work (ChromHMM's own rule, a log-likelihood change below 0.001, stops some runs after
# 27 iterations and others after 200). The port has no -d and keeps ChromHMM's rule; the CSV records the iterations.

import csv
import datetime
import os
import platform
import re
import subprocess
import sys
import time

# CPUs given to the threads, in order: n threads run on the first n (taskset). These are the four fast cores (Zen 5,
# CPUs 0-3) of the Ryzen AI 9 HX 370 the benchmark was written on; [] runs without pinning.
CPUS = [2, 3, 1, 0]
# thread counts for -p, on all chromosomes (counts above the number of chromosomes or of CPUS are not run)
THREADS = [1, 2, 3, 4]
# numbers of states, on all chromosomes; the thread and chromosome series use NUMSTATES
STATES = [4, 8, 12, 16]
NUMSTATES = 8
# Java's -d: training stops once the log-likelihood gains less than this; -1 = never, always 200 iterations
CONVERGEDELTA = -1

# each program's command line up to LearnModel's options
PROGRAMS = {
    'java':         ['java', '-Xmx8000M', '-jar', 'chromhmm/ChromHMM.jar', 'LearnModel'],
    # Java ChromHMM with the tensor forward-backward (build it first: implementations/tensor-java/build.sh)
    'tensor-java':  ['java', '-Xmx8000M', '-jar', 'implementations/tensor-java/ChromHMM.jar', 'LearnModel', '-tensor'],
    'port-numba':   ['python3', 'implementations/port/ChromHMM.py', '--numba-jit=yes', 'LearnModel'],
    'tensor-numpy': ['python3', 'implementations/tensor/ChromHMM.py', '--numba-jit=no', 'LearnModel'],
    'tensor-numba': ['python3', 'implementations/tensor/ChromHMM.py', '--numba-jit=yes', 'LearnModel'],
}
FIELDS = ['machine', 'date', 'program', 'multicore', 'threads', 'chromosomes', 'bins', 'states', 'images', 'cpus',
          'iterations', 'loglike', 'train_s', 'wall_s']
KEY = ['machine', 'program', 'multicore', 'threads', 'chromosomes', 'states', 'images']
# last line of the iteration table that every version prints: iteration, log-likelihood, change, total seconds
ITERATION = re.compile(r'^\s*(\d+)\s+(-?\d+\.\d+)\s+(-|-?\d+\.\d+)\s+(\d+\.\d+)\s*$')


def machineName():
    # the CPU model, as the label of the machine in the CSV and the plots
    try:
        with open('/proc/cpuinfo') as f:
            for szline in f:
                if szline.startswith('model name'):
                    return szline.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def runList(numchromosomes):
    # One tuple per run: (program, multicore, threads, chromosomes, states, images). multicore False is the default
    # training (incremental EM on one thread), True is -p threads (standard Baum-Welch, one chromosome per thread,
    # Java, tensor-java and tensor numba). The port has neither -p nor -noimage: it runs only as the pipeline does.
    maxthreads = min(numchromosomes, len(CPUS)) if CPUS else numchromosomes

    def onethread(nchromosomes, numstates, bimages):
        programs = ['java', 'tensor-java', 'tensor-numba', 'tensor-numpy'] + (['port-numba'] if bimages else [])
        return [(program, False, 1, nchromosomes, numstates, bimages) for program in programs]

    def multicore(nthreads, nchromosomes, numstates, bimages):
        return [(program, True, nthreads, nchromosomes, numstates, bimages)
                for program in ('java', 'tensor-java', 'tensor-numba')]

    runs = []
    for bimages in (False, True):
        # thread counts, on all chromosomes; with the images too, as the pipeline runs
        runs += onethread(numchromosomes, NUMSTATES, bimages)
        for nthreads in THREADS:
            if nthreads <= maxthreads:
                runs += multicore(nthreads, numchromosomes, NUMSTATES, bimages)
    for nchromosomes in range(1, numchromosomes + 1):
        # the first 1, 2, ... chromosomes; -p with one thread per chromosome
        runs += onethread(nchromosomes, NUMSTATES, False)
        runs += multicore(min(nchromosomes, maxthreads), nchromosomes, NUMSTATES, False)
    for numstates in STATES:
        runs += onethread(numchromosomes, numstates, False) + multicore(maxthreads, numchromosomes, numstates, False)
    return list(dict.fromkeys(runs))


def makeSubsets(szbinarydir, szworkdir):
    # workdir/binary_<k>: links to the first k binary files (by name); returns {k: (directory, number of bins)}
    szfiles = sorted(f for f in os.listdir(szbinarydir) if '_binary' in f and not f.startswith('.'))
    subsets = {}
    nbins = 0
    for nk, szfile in enumerate(szfiles, 1):
        with open(os.path.join(szbinarydir, szfile)) as f:
            nbins += sum(1 for _ in f) - 2    # two header lines: cell and chromosome, then the marks
        szdir = os.path.join(szworkdir, 'binary_%d' % nk)
        os.makedirs(szdir, exist_ok=True)
        for szlink in szfiles[:nk]:
            if not os.path.lexists(os.path.join(szdir, szlink)):
                os.symlink(os.path.abspath(os.path.join(szbinarydir, szlink)), os.path.join(szdir, szlink))
        subsets[nk] = (szdir, nbins)
    return subsets


def learnModel(program, bmulticore, nthreads, szbinarydir, numstates, bimages, szoutdir):
    # runs one LearnModel; returns its wall time in seconds and the last line of its iteration table
    command = list(PROGRAMS[program])
    if program != 'port-numba':
        command += ['-d', str(CONVERGEDELTA)]
    if not bimages:
        command.append('-noimage')
    if bmulticore:
        command += ['-p', str(nthreads)]
    if program.startswith('java'):
        command += ['-init', 'random', '-nobed', '-noautoopen', szbinarydir, szoutdir, str(numstates), 'hg38']
    else:
        command += [szbinarydir, szoutdir, str(numstates)]
    if CPUS:
        command = ['taskset', '-c', ','.join(str(ncpu) for ncpu in CPUS[:nthreads])] + command
    t0 = time.perf_counter()
    with open(szoutdir + '.log', 'w') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    dwall = time.perf_counter() - t0
    lastline = None
    with open(szoutdir + '.log') as log:
        for szline in log:
            if ITERATION.match(szline):
                lastline = ITERATION.match(szline)
    if result.returncode != 0 or lastline is None:
        print('FAILED (see %s.log): %s' % (szoutdir, ' '.join(command)))
        return None, None
    return dwall, lastline


def main(szbinarydir, szworkdir, szresults):
    os.makedirs(szworkdir, exist_ok=True)
    if os.path.dirname(szresults):
        os.makedirs(os.path.dirname(szresults), exist_ok=True)
    szmachine = machineName()
    subsets = makeSubsets(szbinarydir, szworkdir)
    done = set()
    if os.path.exists(szresults):
        with open(szresults) as f:
            done = {tuple(row[szfield] for szfield in KEY) for row in csv.DictReader(f)}
    else:
        with open(szresults, 'w', newline='') as f:
            csv.DictWriter(f, FIELDS).writeheader()

    runs = runList(len(subsets))
    todo = [run for run in runs
            if (szmachine, run[0], str(run[1]), str(run[2]), str(run[3]), str(run[4]), str(run[5])) not in done]
    print('%s: %d runs, %d already in %s' % (szmachine, len(runs), len(runs) - len(todo), szresults))

    bwarm = set()
    for nrun, (program, bmulticore, nthreads, nchromosomes, numstates, bimages) in enumerate(todo, 1):
        szsubset, nbins = subsets[nchromosomes]
        if program.endswith('numba') and program not in bwarm:
            # untimed run first: numba compiles the kernels once and keeps them in __pycache__
            learnModel(program, False, 1, subsets[1][0], NUMSTATES, program == 'port-numba',
                       os.path.join(szworkdir, 'warmup_' + program))
            bwarm.add(program)
        szname = '%s_%s%d_%dchrom_%dstates%s' % (program, 'p' if bmulticore else 'default', nthreads, nchromosomes,
                                                  numstates, '' if bimages else '_noimage')
        dwall, lastline = learnModel(program, bmulticore, nthreads, szsubset, numstates, bimages,
                                     os.path.join(szworkdir, szname))
        if dwall is None:
            continue
        row = {'machine': szmachine, 'date': datetime.date.today().isoformat(), 'program': program,
               'multicore': bmulticore, 'threads': nthreads, 'chromosomes': nchromosomes, 'bins': nbins,
               'states': numstates, 'images': bimages,
               'cpus': ' '.join(str(ncpu) for ncpu in CPUS[:nthreads]) if CPUS else 'any',
               'iterations': int(lastline.group(1)), 'loglike': lastline.group(2),
               'train_s': lastline.group(4), 'wall_s': '%.3f' % dwall}
        with open(szresults, 'a', newline='') as f:
            csv.DictWriter(f, FIELDS).writerow(row)
        print('%3d/%d %-48s %8.2f s wall, %3d iterations' % (nrun, len(todo), szname, dwall, row['iterations']),
              flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit('usage: python3 benchmarks/bench_learnmodel.py binarydir workdir results.csv')
    main(*sys.argv[1:])
