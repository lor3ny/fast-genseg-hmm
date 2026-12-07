# ChromHMM.py - Python port of the ChromHMM functions called by run_pipeline.sh.
#
# Only the code paths used by the pipeline are ported, with ChromHMM's default values:
#   step 2  BinarizeBam       single-end BAM, no control             (Preprocessing.java)
#   step 3  LearnModel        -init random (seed 999) -nobed         (ChromHMM.java)
#   step 4  MakeSegmentation  no options                             (ChromHMM.java)
# Java sources: chromhmm/edu/mit/compbio/ChromHMM/
#
# Run from the repository root:
#   python3 implementations/port/ChromHMM.py BinarizeBam      chromsizes bamdir cellmarkfiletable outputdir
#   python3 implementations/port/ChromHMM.py LearnModel       [-d convergedelta] [-noimage] binarydir outputdir numstates
#   python3 implementations/port/ChromHMM.py MakeSegmentation modelfile binarydir outputdir
#
# Option --numba-jit=yes|no (default yes, anywhere on the command line): forwardBackward, the loop
# over every bin, is compiled with numba, or runs as plain Python (same results, much slower).
# Option -noimage (LearnModel, as Java's -noimage): the emission and transition images are not written.
# Option -d convergedelta (LearnModel, as Java's -d): training stops once the log-likelihood gains less than this
# (default 0.001); a negative value turns the test off, so training runs all 200 iterations.
#
# Small sums are written as plain loops in the same order as the Java code, so the results
# match ChromHMM's up to the last digits.

import gzip
import math
import os
import struct
import sys
import time
from decimal import Decimal

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

EPSILONEMISSIONS = 10.0 ** -300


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
# Step 2: BinarizeBam
# ---------------------------------------------------------------------------------------------

def makeBinaryDataFromBed(szchromlengthfile, szmarkdir, szcellmarkfiletable, szoutputbinarydir,
                          nshift=100, noffsetleft=0, noffsetright=1, nbinsize=200,
                          dpoissonthresh=0.0001, dfoldthresh=0, bcontainsthresh=True, dcountthresh=0):
    # Step 2 (Preprocessing.java:1026). Counts reads in 200 bp bins, computes a Poisson threshold per mark
    # and writes <cell>_<chrom>_binary.txt (1 = count >= threshold) for every chromosome that has reads.

    # chromosome names and lengths
    chroms = []
    lengths = []
    for szLine in open(szchromlengthfile):
        if szLine.strip():
            st = szLine.split()
            chroms.append(st[0])
            lengths.append(int(st[1]))
    hmchrom = {szchrom: nchrom for nchrom, szchrom in enumerate(chroms)}

    # cell mark file table: (cell, mark) -> list of BAM files
    hscells = []
    hsmarks = set()
    hmfiles = {}
    for szLine in open(szcellmarkfiletable):
        if szLine.strip():
            st = szLine.rstrip('\n').split('\t')
            szcell, szmark, szfile = st[0].strip(), st[1].strip(), st[2].strip()
            if szcell not in hscells:
                hscells.append(szcell)
            hsmarks.add(szmark)
            alfiles = hmfiles.setdefault(szcell + '\t' + szmark, [])
            if szfile not in alfiles:
                alfiles.append(szfile)
    marks = sorted(hsmarks)

    # grid[nchrom][nbin, nmark] = read count
    grid = [np.zeros((nlength // nbinsize, len(marks)), dtype=np.int64) for nlength in lengths]

    for szcell in hscells:
        bpresent = np.zeros(len(chroms), dtype=bool)
        bpresentmarks = np.zeros(len(marks), dtype=bool)
        loadGrid(grid, bpresent, bpresentmarks, marks, nshift, nbinsize, noffsetleft, noffsetright,
                 hmfiles, szcell, szmarkdir, hmchrom)
        thresholds = determineMarkThresholdsFromBinnedDataArray(grid, bpresent, dpoissonthresh, dfoldthresh,
                                                                bcontainsthresh, dcountthresh)
        for nchrom in range(len(chroms)):
            if bpresent[nchrom]:
                szfile = szoutputbinarydir + '/' + szcell + '_' + chroms[nchrom] + '_binary.txt'
                print('Writing to file ' + szfile)
                calls = np.where(thresholds <= grid[nchrom], '1', '0')
                calls[:, ~bpresentmarks] = '2'
                with open(szfile, 'w') as pw:
                    pw.write(szcell + '\t' + chroms[nchrom] + '\n')
                    pw.write('\t'.join(marks) + '\n')
                    pw.writelines('\t'.join(row) + '\n' for row in calls)


def loadGrid(grid, bpresent, bpresentmarks, marks, nshift, nbinsize, noffsetleft, noffsetright,
             hmfiles, szcell, szmarkdir, hmchrom):
    # Step 2 (Preprocessing.java:88). Adds every mapped read of the cell's BAMs to the count of its bin.
    # A read is shifted by nshift bp in its direction: + strand from its start, - strand from its end.
    # BAMs listed with the same cell and mark are pooled into the same counts.
    for grid_nchrom in grid:
        grid_nchrom[:] = 0

    for nmark, szmark in enumerate(marks):
        alfiles = hmfiles.get(szcell + '\t' + szmark)
        if alfiles is None:
            # mark missing for this cell: written as 2
            for grid_nchrom in grid:
                grid_nchrom[:, nmark] = -1
            continue
        bpresentmarks[nmark] = True

        for szfile in alfiles:
            # a BAM file is a series of gzip blocks; the decompressed bytes are the header then the reads
            data = gzip.open(szmarkdir + '/' + szfile).read()
            nl_text = struct.unpack_from('<i', data, 4)[0]
            noff = 8 + nl_text
            nref = struct.unpack_from('<i', data, noff)[0]
            noff += 4
            refnames = []
            for _ in range(nref):
                nl_name = struct.unpack_from('<i', data, noff)[0]
                refnames.append(data[noff + 4:noff + 3 + nl_name].decode())
                noff += 8 + nl_name

            while noff < len(data):
                nblocksize, nrefid, npos, nl_readname, _, _, ncigar, nflag = struct.unpack_from('<iiiBBHHH', data, noff)
                cigar = struct.unpack_from('<%dI' % ncigar, data, noff + 36 + nl_readname)
                noff += 4 + nblocksize

                # unmapped
                if nflag & 4:
                    continue
                szchrom = refnames[nrefid] if nrefid >= 0 else '*'
                nchrom = hmchrom.get(szchrom)
                if nchrom is None:
                    continue

                # 0-based start and 1-based end of the alignment (CIGAR ops M, D, N, =, X cover the reference)
                nstartorig = npos
                nendorig = npos + sum(c >> 4 for c in cigar if (c & 15) in (0, 2, 3, 7, 8))
                if nflag & 16:
                    nbin = int((nendorig - noffsetright - nshift) / nbinsize)    # Java division: truncates toward 0
                else:
                    nbin = int((nstartorig - noffsetleft + nshift) / nbinsize)

                if 0 <= nbin < len(grid[nchrom]):
                    grid[nchrom][nbin, nmark] += 1
                    bpresent[nchrom] = True


def determineMarkThresholdsFromBinnedDataArray(grid, bpresent, dpoissonthresh, dfoldthresh, bcontainsthresh, dcountthresh):
    # Step 2 (Preprocessing.java:2600). For each mark: lambda = average reads per bin over the chromosomes
    # with reads; the threshold is the smallest count whose Poisson upper tail is below dpoissonthresh.
    dcumthreshold = 1 - dpoissonthresh
    nummarks = grid[0].shape[1]
    sumtags = [0.0] * nummarks
    ntotallocs = 0
    for nchrom in range(len(grid)):
        if bpresent[nchrom]:
            for nmark in range(nummarks):
                sumtags[nmark] += float(grid[nchrom][:, nmark].sum())
            ntotallocs += len(grid[nchrom])

    thresholds = np.zeros(nummarks)
    for nj in range(nummarks):
        dlambda = sumtags[nj] / ntotallocs
        dcum = 0.0
        nthresh = 0
        dlogfactorial = 0.0
        while dcum <= dcumthreshold:
            dprob = math.exp(math.log(dlambda) * nthresh - dlambda - dlogfactorial)
            dcum += dprob
            nthresh += 1
            dlogfactorial += math.log(nthresh)
        if bcontainsthresh:
            nthresh -= 1
        thresholds[nj] = max(math.ceil(dfoldthresh * dlambda), nthresh, 1, math.ceil(dcountthresh))
    return thresholds


# ---------------------------------------------------------------------------------------------
# Steps 3 and 4: forward-backward on one chromosome (shared by LearnModel and MakeSegmentation)
# ---------------------------------------------------------------------------------------------

def forwardBackward(obs, traindataObservedValues, traindataNotMissing, emissionprobs, probinit, transitionprobs,
                    alpha, scale, gamma, gammaObservedSum, sxi, dloglike):
    # Same code as inside trainParameters (ChromHMM.java:9000) and makeSegmentation (ChromHMM.java:6187).
    # It loops over every bin, so main compiles it with numba unless --numba-jit=no.
    # Fills gamma (posterior of each state in each bin), adds the expected counts to gammaObservedSum
    # (per observation combination) and sxi (transitions), and returns dloglike + log P(chromosome).
    # Java skips eliminated transitions with index lists; here they are exact zeros, which gives the same sums.
    numstates = probinit.shape[0]
    numdatasets = traindataObservedValues.shape[1]
    numtime = obs.shape[0]

    # emission probability of each observation combination in each state (marks independent)
    emissionproducts = np.zeros((traindataObservedValues.shape[0], numstates))
    for ni in range(emissionproducts.shape[0]):
        ballzero = True
        for ns in range(numstates):
            dproduct = 1.0
            for nmod in range(numdatasets):
                if traindataNotMissing[ni, nmod]:
                    if traindataObservedValues[ni, nmod]:
                        dproduct *= emissionprobs[ns, nmod, 1]
                    else:
                        dproduct *= emissionprobs[ns, nmod, 0]
            emissionproducts[ni, ns] = dproduct
            if dproduct >= EPSILONEMISSIONS:
                ballzero = False
        if ballzero:
            for ns in range(numstates):
                emissionproducts[ni, ns] = EPSILONEMISSIONS

    # forward pass, alpha normalised to sum 1 in every bin; scale[nt] is the normaliser
    dscale = 0.0
    for ns in range(numstates):
        alpha[0, ns] = probinit[ns] * emissionproducts[obs[0], ns]
        dscale += alpha[0, ns]
    scale[0] = dscale
    for ns in range(numstates):
        alpha[0, ns] /= dscale
    dloglike += np.log(dscale)

    for nt in range(1, numtime):
        dscale = 0.0
        for ns in range(numstates):
            dtempsum = 0.0
            for nj in range(numstates):
                dtempsum += transitionprobs[nj, ns] * alpha[nt - 1, nj]
            alpha[nt, ns] = dtempsum * emissionproducts[obs[nt], ns]
            dscale += alpha[nt, ns]
        scale[nt] = dscale
        for ns in range(numstates):
            alpha[nt, ns] /= dscale
        dloglike += np.log(dscale)

    # backward pass
    beta_nt = np.zeros(numstates)
    beta_ntp1 = np.zeros(numstates)
    tempproductbetaemiss = np.zeros(numstates)
    sumforsxi = np.zeros((numstates, numstates))

    nlastindex = numtime - 1
    for ns in range(numstates):
        beta_ntp1[ns] = 1.0 / scale[nlastindex]
    ddenom = 0.0
    for ns in range(numstates):
        gamma[nlastindex, ns] = alpha[nlastindex, ns] * beta_ntp1[ns]
        ddenom += gamma[nlastindex, ns]
    if ddenom > 0:
        for ns in range(numstates):
            gamma[nlastindex, ns] /= ddenom
    for ns in range(numstates):
        gammaObservedSum[obs[nlastindex], ns] += gamma[nlastindex, ns]

    for nt in range(nlastindex - 1, -1, -1):
        for ns in range(numstates):
            tempproductbetaemiss[ns] = beta_ntp1[ns] * emissionproducts[obs[nt + 1], ns]

        for ni in range(numstates):
            dtempsum = 0.0
            for nj in range(numstates):
                dtempsum += transitionprobs[ni, nj] * tempproductbetaemiss[nj]
            dratio = dtempsum / scale[nt]
            if dratio > 1.7976931348623157e308:
                beta_nt[ni] = 1.7976931348623157e308
            else:
                beta_nt[ni] = dratio

        # posterior of each state
        ddenom = 0.0
        for ns in range(numstates):
            gamma[nt, ns] = alpha[nt, ns] * beta_nt[ns]
            ddenom += gamma[nt, ns]
        if ddenom > 0:
            for ns in range(numstates):
                gamma[nt, ns] /= ddenom
        for ns in range(numstates):
            gammaObservedSum[obs[nt], ns] += gamma[nt, ns]

        # posterior of each transition nt -> nt+1
        dsum = 0.0
        for ni in range(numstates):
            for nj in range(numstates):
                dtempval = transitionprobs[ni, nj] * alpha[nt, ni] * tempproductbetaemiss[nj]
                dsum += dtempval
                sumforsxi[ni, nj] = dtempval
        if dsum > 0:
            for ni in range(numstates):
                for nj in range(numstates):
                    sxi[ni, nj] += sumforsxi[ni, nj] / dsum

        beta_nt, beta_ntp1 = beta_ntp1, beta_nt

    return dloglike


# ---------------------------------------------------------------------------------------------
# Steps 3 and 4: the model
# ---------------------------------------------------------------------------------------------

class ChromHMM:

    def __init__(self, szinputdir, szoutputdir, numstates=0, nseed=None, szInitFile=None, bprintimage=True):
        # Steps 3 and 4: constructor (ChromHMM.java:732 for LearnModel, ChromHMM.java:888 for MakeSegmentation).
        # LearnModel gives numstates and the seed, MakeSegmentation gives the model file; bprintimage is False
        # with -noimage.
        self.bprintimage = bprintimage
        self.szinputdir = szinputdir
        self.szoutputdir = szoutputdir
        self.numstates = numstates
        self.szInitFile = szInitFile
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

        # value and presence of each mark in each combination, and which combinations each chromosome has
        self.traindataObservedValues = np.array([[ch == '1' for ch in sz] for sz in hmObserved])
        self.traindataNotMissing = np.array([[ch != '2' for ch in sz] for sz in hmObserved])
        self.traindataObservedSeqFlags = np.zeros((len(self.chromfiles), len(hmObserved)), dtype=bool)
        for nseq in range(len(self.chromfiles)):
            self.traindataObservedSeqFlags[nseq, np.unique(self.traindataObservedIndex[nseq])] = True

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
        # Step 3 (ChromHMM.java:9000). Incremental EM: every chromosome keeps its own expected counts;
        # in iteration 1 the M-step runs after the last chromosome, afterwards after every chromosome,
        # always summing the newest counts of all chromosomes.
        numstates = self.numstates
        numseq = len(self.traindataObservedIndex)
        numcombo = len(self.traindataObservedValues)
        dzerotransitioncutoff = 10.0 ** -self.nzerotransitionpower

        nmaxtime = max(len(obs) for obs in self.traindataObservedIndex)
        alpha = np.zeros((nmaxtime, numstates))
        gamma = np.zeros((nmaxtime, numstates))
        scale = np.zeros(nmaxtime)
        gammainitstore = np.zeros((numseq, numstates))
        sxistore = np.zeros((numseq, numstates, numstates))
        gammaksumstore = np.zeros((numseq, numstates, self.numdatasets, self.numbuckets))
        gammaObservedSum = np.zeros((numcombo, numstates))

        nelim = 0
        ltimeitr = time.time()
        dprevloglike = -math.inf
        niteration = 1
        bconverged = False
        while not bconverged:
            self.dloglike = 0.0
            for nseq in range(numseq):
                # E-step on this chromosome with the current parameters
                gammaksumstore[nseq] = 0
                sxistore[nseq] = 0
                gammaObservedSum[:] = 0
                self.dloglike = forwardBackward(self.traindataObservedIndex[nseq], self.traindataObservedValues,
                                                self.traindataNotMissing, self.emissionprobs, self.probinit,
                                                self.transitionprobs, alpha, scale, gamma, gammaObservedSum,
                                                sxistore[nseq], self.dloglike)
                for ns in range(numstates):
                    gammainitstore[nseq, ns] = gamma[0, ns]

                # expected number of bins with each mark value in each state
                for nindex in range(numcombo):
                    if self.traindataObservedSeqFlags[nseq, nindex]:
                        for ns in range(numstates):
                            for nmark in range(self.numdatasets):
                                if self.traindataNotMissing[nindex, nmark]:
                                    if self.traindataObservedValues[nindex, nmark]:
                                        gammaksumstore[nseq, ns, nmark, 1] += gammaObservedSum[nindex, ns]
                                    else:
                                        gammaksumstore[nseq, ns, nmark, 0] += gammaObservedSum[nindex, ns]

                if niteration > 1 or nseq == numseq - 1:
                    # M-step: sum the counts of all chromosomes and normalise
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
                                    nelim += 1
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
            # dconvergediff is only enforced if >= 0 (ChromHMM.java:8973)
            bconverged = niteration >= self.nmaxiterations or (ddiff < self.dconvergediff and self.dconvergediff >= 0)
            if niteration == 1:
                print('%10s %25s %10s %20s' % ('Iteration', 'Estimated Log Likelihood', 'Change', 'Total Time (secs)'))
                print('%10s %25s %10s %20s' % (niteration, '%.3f' % self.dloglike, '-', '%.1f' % dtimechange))
            else:
                print('%10s %25s %10s %20s' % (niteration, '%.3f' % self.dloglike, '%.3f' % ddiff, '%.1f' % dtimechange))
            niteration += 1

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
        gamma = np.zeros((nmaxtime, numstates))
        scale = np.zeros(nmaxtime)
        gammaObservedSum = np.zeros((len(self.traindataObservedValues), numstates))    # not used here
        sxi = np.zeros((numstates, numstates))                                           # not used here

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
            forwardBackward(obs, self.traindataObservedValues, self.traindataNotMissing, self.emissionprobs,
                            self.probinit, self.transitionprobs, alpha, scale, gamma, gammaObservedSum, sxi, 0.0)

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
    # --numba-jit=yes (default) compiles forwardBackward with numba, --numba-jit=no runs it as plain Python
    bnumbajit = True
    args = []
    for arg in sys.argv[1:]:
        if arg.startswith('--numba-jit='):
            bnumbajit = (arg == '--numba-jit=yes')
        else:
            args.append(arg)
    if bnumbajit:
        import numba
        forwardBackward = numba.njit(cache=True, error_model='numpy')(forwardBackward)

    szcommand = args[0]

    if szcommand == 'BinarizeBam':
        # Step 2: BinarizeBam chromsizes bamdir cellmarkfiletable outputdir
        os.makedirs(args[4], exist_ok=True)
        makeBinaryDataFromBed(args[1], args[2], args[3], args[4])

    elif szcommand == 'LearnModel':
        # Step 3: LearnModel [-d convergedelta] [-noimage] binarydir outputdir numstates
        #         (= Java -init random -nobed, seed 999)
        bprintimage = True
        dconvergediff = 0.001
        while args[1] in ('-d', '-noimage'):
            if args[1] == '-d':
                dconvergediff = float(args.pop(2))
            else:
                bprintimage = False
            del args[1]
        os.makedirs(args[2], exist_ok=True)
        theHMM = ChromHMM(args[1], args[2], numstates=int(args[3]), nseed=999, bprintimage=bprintimage)
        theHMM.dconvergediff = dconvergediff
        theHMM.buildModel()

    elif szcommand == 'MakeSegmentation':
        # Step 4: MakeSegmentation modelfile binarydir outputdir
        os.makedirs(args[3], exist_ok=True)
        theHMM = ChromHMM(args[2], args[3], szInitFile=args[1])
        theHMM.makeSegmentation()
