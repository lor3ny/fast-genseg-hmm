# plot_pipeline.py - the end-to-end time of every version in one run of run_pipeline.sh (a folder out/<name>_<date>_
# <time>/), as a grid of bar plots:
#   rows     "Sequential chromosomes": the versions on one thread, the GPU one (tensor-cuda) and 2p-tensor-java (2
#            threads inside each chromosome) when its section runs; "Parallel, <threads> threads": ChromHMM's own
#            parallel training (java-p, one chromosome per thread, -p <threads>) and the versions on <threads>
#            threads: those with OpenMP threads inside each chromosome (folder names ending in -omp) and the -p ones
#            (ending in -p). <threads> is the run's, from its machine.txt. A row shows only when one of its versions
#            ran.
#   columns  without the images (<run>/no-images/), then with them (<run>/with-images/)
# One bar per version, split into its three steps (binarization, training, segmentation), labelled with its time and
# its speedup over the baseline of its row in the same column: the original ChromHMM (java) on one thread for the
# first row, the original ChromHMM on <threads> threads (java-p) for the second, always, also for the -omp versions.
# Saved as <run>/end_to_end.png.
# In each row the versions go from the fastest without images (top) to the slowest; below a dotted line come the
# baselines (the Python port, then the original ChromHMM, always the bottom bar).
# Under the title it describes the run, from its machine.txt (CPU, GPU, threads, date), and the input, read from
# input/ and from the binary files of the run: the mark and cell names of its cellmarkfiletable.txt, the chromosomes
# and their bins, and the alignment the BAM files were cut from (from their samtools header).
# It also prints the times, and whether each version's segmentation is identical to that of the original ChromHMM
# trained the same way: java for the versions that keep ChromHMM's default incremental EM (the -omp ones too),
# java-p for the -p versions (standard Baum-Welch, a slightly different model).
#
# Run from the repository root, after run_pipeline.sh, with the folder of the run:
#   python3 plot_pipeline.py out/zen5-hx370_2026-12-09_14-30-05

import filecmp
import glob
import gzip
import os
import re
import struct
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

RUN = None    # the folder of the run, from the command line
INPUT = 'input'
# the two runs of every version, side by side: without the images on the left
VARIANTS = [('no-images', 'without images (-noimage)'), ('with-images', 'with images')]
# the rows: the versions on one thread, and the versions on the run's threads with ChromHMM's own parallel training
# (-p <threads>); {threads} is the run's number of threads
GROUPS = [('single', 'Sequential chromosomes'), ('parallel', 'Parallel, {threads} threads')]
# each row's original ChromHMM, the baseline of its speedups
ORIGINAL = {'single': 'java', 'parallel': 'java-p'}
# below the dotted line, in this order: the baselines, the original ChromHMM last
BASELINES = {'single': ['port-python', 'port-numba', 'java'], 'parallel': ['java-p']}
# versions of another row shown again in a row, for comparison
SHARED = {}
NAME = {'java': 'Original ChromHMM (Java)', 'java-p': 'Original ChromHMM (Java, -p {threads})',      # others: folder
        '2p-tensor-java': '2p-tensor-java (2 threads)'}
# the versions in the order of run_pipeline.sh; any other folder with times comes after them
ORDER = ['java', 'java-p', 'port-python', 'port-numba', 'tensor-numpy', 'tensor-numba', 'tensor-numba-p',
         'tensor-java', 'tensor-java-p', '2p-tensor-java', 'tensor-cpp', 'tensor-cpp-omp', 'tensor-cpp-blas', 'tensor-cpp-blas-omp',
         'tensor-cuda']
STEPS = [('binarize', 'Binarization'), ('learnmodel', 'Training'), ('segmentation', 'Segmentation')]
COLOR = {'binarize': '#257de0', 'learnmodel': '#f47230', 'segmentation': '#00b894'}
INK, GRID = '#000000', '#e7e7e7'    # text, frames and dividers in black; light vertical gridlines


def groupOf(szversion):
    # the run's threads: ChromHMM's -p (folder names ending in -p) and OpenMP threads inside each chromosome (-omp)
    return 'parallel' if szversion.endswith(('-p', '-omp')) else 'single'


def segmentationReference(szversion):
    # the original ChromHMM trained the same way: -p is standard Baum-Welch, everything else (-omp included)
    # ChromHMM's default incremental EM
    return 'java-p' if szversion.endswith('-p') else 'java'


def readTime(szvariant, szversion, szstep):
    # last line of the time file (GNU time puts a note above it when the command failed)
    szfile = os.path.join(RUN, szvariant, szversion, 'time_%s.txt' % szstep)
    if not os.path.exists(szfile):
        return None
    with open(szfile) as f:
        return float(f.read().split()[-1])


def segmentations(szvariant, szversion):
    # the segmentation files of a version (one per cell: <cell>_<states>_segments.bed)
    return sorted(glob.glob(os.path.join(RUN, szvariant, szversion, 'segmentation', '*_segments.bed')))


def bamHeader(szfile):
    # the SAM header text at the start of a BAM file (BGZF is gzip: read on across its blocks)
    try:
        with gzip.open(szfile, 'rb') as f:
            if f.read(4) != b'BAM\x01':
                return ''
            (ntext,) = struct.unpack('<i', f.read(4))
            return f.read(ntext).decode('ascii', 'replace')
    except OSError:
        return ''


def headerTags(szheader, szrecord, sztag):
    # the values of one tag (SM, AS, CL ...) in the header lines of one record type (@RG, @SQ, @PG ...)
    values = []
    for szline in szheader.splitlines():
        fields = szline.split('\t')
        if fields[0] == szrecord:
            values += [szfield[len(sztag) + 1:] for szfield in fields[1:] if szfield.startswith(sztag + ':')]
    return values


def chromosomeList(names):
    # chromosomes in natural order, consecutive numbers as a range: chr1-22, chrX, chrY
    def key(sz):
        szname = sz[3:] if sz.startswith('chr') else sz
        return (0, int(szname), '') if szname.isdigit() else (1, 0, szname)
    names = sorted(set(names), key=key)
    parts, nstart = [], 0
    while nstart < len(names):
        nend = nstart
        while (nend + 1 < len(names) and key(names[nend])[0] == 0 and key(names[nend + 1])[0] == 0
               and key(names[nend + 1])[1] == key(names[nend])[1] + 1):
            nend += 1
        parts.append(names[nstart] if nend - nstart < 2 else '%s-%d' % (names[nstart], key(names[nend])[1]))
        if nend - nstart == 1:
            parts.append(names[nend])
        nstart = nend + 1
    return ', '.join(parts)


def readMachine():
    # the first block of the run's machine.txt ("key:  value" lines, up to the first empty line), as a dict
    machine = {}
    szfile = os.path.join(RUN, 'machine.txt')
    if os.path.exists(szfile):
        with open(szfile) as f:
            for szline in f:
                match = re.match(r'([a-z ]+):\s+(.*)$', szline.rstrip('\n'))
                if not match:
                    break
                machine[match.group(1)] = match.group(2).strip()
    return machine


def describeRun(machine):
    # one line on the run: its folder, the CPU and the GPU (model and name), the threads, when it started
    parts = ['Run: ' + os.path.basename(os.path.normpath(RUN))]
    for szdevice in ('cpu', 'gpu'):
        szname = machine.get(szdevice + ' name', '-')
        if szname != '-':
            szmodel = machine.get(szdevice + ' model', '').split(',')[0].strip()
            szmodel = '' if szmodel == '-' else szmodel    # no model recorded (e.g. no GPU driver)
            parts.append('%s: %s' % (szdevice.upper(), szmodel + (' (%s)' % szname if szmodel else szname)))
    if 'threads' in machine:
        parts.append('%s threads' % machine['threads'])
    if 'host' in machine:
        parts.append('host ' + machine['host'])
    return ' · '.join(parts)


def describeInput():
    # two lines on the input: mark and cell names, chromosomes and bins; which alignment each chromosome comes from
    # the table of the run (only its chromosomes, see run_pipeline.sh), or the whole input if the run has none
    sztable = os.path.join(RUN, 'cellmarkfiletable.txt')
    if not os.path.exists(sztable):
        sztable = os.path.join(INPUT, 'cellmarkfiletable.txt')
    with open(sztable) as f:
        table = [szline.rstrip('\n').split('\t') for szline in f if szline.strip()]
    sources = {}
    for szcell, szmark, szbam in table:
        szheader = bamHeader(os.path.join(INPUT, 'bam', szbam))
        szassembly = ', '.join(sorted(set(headerTags(szheader, '@SQ', 'AS'))))
        for szcommand in headerTags(szheader, '@PG', 'CL'):
            # "samtools view ... -o <bam> <source bam> <chromosome>": the alignment the chromosome was cut from
            tokens = szcommand.split()
            if tokens[:2] != ['samtools', 'view']:
                continue
            szoutput = tokens[tokens.index('-o') + 1] if '-o' in tokens[:-1] else None
            for ntoken, sztoken in enumerate(tokens):
                if sztoken.endswith('.bam') and sztoken != szoutput:
                    szsource = os.path.basename(sztoken) + (' (%s)' % szassembly if szassembly else '')
                    sources.setdefault(szsource, []).extend(t for t in tokens[ntoken + 1:] if not t.startswith('-'))
                    break

    # chromosomes and bins from the binary files of a run (a header line with the chromosome, one with the marks)
    chromosomes, nbins = [], 0
    for szbinary in sorted(glob.glob(os.path.join(RUN, '*', '*', 'binary'))):
        binaries = sorted(glob.glob(os.path.join(szbinary, '*_binary*')))
        if binaries:
            for szfile in binaries:
                with open(szfile) as f:
                    chromosomes.append(f.readline().split()[1])
                    nbins += sum(1 for _ in f) - 1
            break
    marks = list(dict.fromkeys(row[1] for row in table))
    cells = list(dict.fromkeys(row[0] for row in table))
    lines = ['Input: mark%s %s, cell%s %s · %d chromosome%s (%s), %.2fM bins' % (
        's' if len(marks) > 1 else '', ', '.join(marks), 's' if len(cells) > 1 else '', ', '.join(cells),
        len(chromosomes), 's' if len(chromosomes) != 1 else '', chromosomeList(chromosomes), nbins / 1e6)]
    for szsource, regions in sources.items():
        lines.append('%s taken from %s' % (chromosomeList(regions), szsource))
    if not sources:
        lines.append('BAM files: ' + ', '.join(row[2] for row in table))
    return lines


def main():
    # times of every complete run: times[variant][version][step]
    times = {}
    for szvariant, _ in VARIANTS:
        szdir = os.path.join(RUN, szvariant)
        folders = sorted(d for d in os.listdir(szdir) if os.path.isdir(os.path.join(szdir, d))) if os.path.isdir(szdir) else []
        for szversion in [v for v in ORDER if v in folders] + [v for v in folders if v not in ORDER]:
            steps = {s: readTime(szvariant, szversion, s) for s, _ in STEPS}
            if all(t is not None for t in steps.values()):
                times.setdefault(szvariant, {})[szversion] = steps
    variants = [(v, szlabel) for v, szlabel in VARIANTS if v in times]
    if not variants:
        raise SystemExit('no complete run in %s/: run run_pipeline.sh first' % RUN)
    total = {v: {szversion: sum(steps.values()) for szversion, steps in times[v].items()} for v, _ in variants}

    # the versions of each row, the same order in both columns: fastest first by the time without images (else
    # with), then the baselines
    def key(szversion):
        return next(total[v][szversion] for v in ('no-images', 'with-images') if v in total and szversion in total[v])
    allversions = list(dict.fromkeys(szversion for v, _ in variants for szversion in times[v]))
    machine = readMachine()
    szthreads = machine.get('threads', '?')
    rows = []
    for szgroup, szgrouplabel in GROUPS:
        szgrouplabel = szgrouplabel.format(threads=szthreads)
        mine = [v for v in allversions if groupOf(v) == szgroup or v in SHARED.get(szgroup, [])]
        if any(groupOf(v) == szgroup for v in mine):
            ordered = sorted((v for v in mine if v not in BASELINES[szgroup]), key=key) + \
                [v for v in BASELINES[szgroup] if v in mine]
            rows.append((szgroup, szgrouplabel, ordered))
            if ORIGINAL[szgroup] not in mine:
                print('warning: %s did not run: the row "%s" has no baseline, so no speedups (enable its section in '
                      'run_pipeline.sh)' % (ORIGINAL[szgroup], szgrouplabel))

    def speedup(szvariant, szgroup, szversion):
        szoriginal = ORIGINAL[szgroup]
        if szversion == szoriginal or szoriginal not in total[szvariant]:
            return None
        return total[szvariant][szoriginal] / total[szvariant][szversion]

    lines = [describeRun(machine)] + describeInput()
    print('\n'.join(lines))
    for szgroup, szgrouplabel, versions in rows:
        for szvariant, szlabel in variants:
            print('\n%s, %s\n%-20s %12s %10s %14s %10s %9s   %s' % (
                szgrouplabel, szlabel, 'version', 'binarize (s)', 'train (s)', 'segment (s)', 'total (s)',
                'speedup', 'segmentation'))
            for szversion in versions:
                if szversion not in times[szvariant]:
                    continue
                steps = times[szvariant][szversion]
                szreference = segmentationReference(szversion)
                beds, refbeds = segmentations(szvariant, szversion), segmentations(szvariant, szreference)
                if szversion == szreference:
                    szsame = 'reference'
                elif beds and [os.path.basename(f) for f in beds] == [os.path.basename(f) for f in refbeds]:
                    bsame = all(filecmp.cmp(a, b, shallow=False) for a, b in zip(beds, refbeds))
                    szsame = ('identical to ' if bsame else 'DIFFERS from ') + szreference
                else:
                    szsame = '-'
                dspeedup = speedup(szvariant, szgroup, szversion)
                print('%-20s %12.1f %10.1f %14.1f %10.1f %9s   %s' % (
                    szversion, steps['binarize'], steps['learnmodel'], steps['segmentation'],
                    total[szvariant][szversion], '%.1fx' % dspeedup if dspeedup else '-', szsame))

    # layout in inches: the header (title, input lines, legend), then each row of boxes with its box titles above
    # and its time axis below; one box per column, all on the same time axis
    dlabels, dbox, dgap, dmargin = 2.3, 6.2, 0.55, 0.3
    dheader = 0.95 + 0.2 * len(lines)
    dtitle, daxis, dbar = 0.4, 0.62, 0.42
    dwidth = dlabels + len(variants) * dbox + (len(variants) - 1) * dgap + dmargin
    dheight = dheader + sum(dtitle + dbar * len(versions) + daxis for _, _, versions in rows)
    fig = plt.figure(figsize=(dwidth, dheight), dpi=150)
    dmax = max(t for v, _ in variants for t in total[v].values())
    dy = dheader
    for szgroup, szgrouplabel, versions in rows:
        dy += dtitle
        dboxheight = dbar * len(versions)
        nbaselines = sum(v in BASELINES[szgroup] for v in versions)
        for ncolumn, (szvariant, szlabel) in enumerate(variants):
            ax = fig.add_axes([(dlabels + ncolumn * (dbox + dgap)) / dwidth, (dheight - dy - dboxheight) / dheight,
                               dbox / dwidth, dboxheight / dheight])
            for nrow, szversion in enumerate(versions):
                if szversion not in times[szvariant]:
                    continue
                dleft = 0.0
                for szstep, _ in STEPS:
                    ax.barh(nrow, times[szvariant][szversion][szstep], left=dleft, height=0.55, color=COLOR[szstep],
                            edgecolor='white', linewidth=1.5)
                    dleft += times[szvariant][szversion][szstep]
                # the time, and the speedup over this row's original ChromHMM in this column
                dspeedup = speedup(szvariant, szgroup, szversion)
                sztext = '  %.1f s' % dleft + ('  (%.1f×)' % dspeedup if dspeedup else '')
                ax.text(dleft, nrow, sztext, va='center', ha='left', fontsize=9, color=INK)
            if 0 < nbaselines < len(versions):
                # a dotted line between the other versions and the baselines
                ax.axhline(len(versions) - nbaselines - 0.5, color=INK, linestyle=(0, (1, 2.5)), linewidth=1)
            ax.set_title('%s, %s' % (szgrouplabel, szlabel), loc='left', fontsize=10.5, color=INK, pad=8)
            ax.set_xlim(0, dmax * 1.3)
            ax.set_ylim(len(versions) - 0.5, -0.5)
            ax.set_yticks(range(len(versions)))
            ax.set_yticklabels([NAME.get(v, v).format(threads=szthreads) for v in versions] if ncolumn == 0 else [])
            ax.set_xlabel('Wall time, s', color=INK, fontsize=9.5)
            for szside in ('top', 'right', 'left', 'bottom'):
                ax.spines[szside].set_color(INK)
                ax.spines[szside].set_linewidth(0.8)
            ax.xaxis.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=INK, labelsize=9)
            ax.tick_params(axis='y', length=0)
        dy += dboxheight + daxis

    # the title, the input lines and the legend start at the left edge of the first box
    dx0 = dlabels / dwidth
    fig.text(dx0, 1 - 0.18 / dheight, 'End-to-End Execution of ChromHMM Versions', fontsize=12.5,
             weight='semibold', color=INK, va='top')
    for nline, szline in enumerate(lines):
        fig.text(dx0, 1 - (0.52 + 0.2 * nline) / dheight, szline, fontsize=9, color=INK, va='top')
    fig.legend(handles=[Patch(color=COLOR[s], label=n) for s, n in STEPS] +
               [Patch(color='none', label='(×) speedup over the original ChromHMM of its row')],
               loc='upper left', bbox_to_anchor=(dx0, 1 - (0.55 + 0.2 * len(lines)) / dheight), ncol=4,
               frameon=False, fontsize=9, labelcolor=INK, handlelength=1.6, borderaxespad=0, borderpad=0)
    szfile = os.path.join(RUN, 'end_to_end.png')
    fig.savefig(szfile, dpi=200, facecolor='white', bbox_inches='tight', pad_inches=0.15)
    print('\nwrote ' + szfile)


if __name__ == '__main__':
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        runs = sorted(d for d in glob.glob(os.path.join('out', '*')) if os.path.isdir(d) and
                      os.path.exists(os.path.join(d, 'machine.txt')))
        raise SystemExit('usage: python3 plot_pipeline.py <folder of a run>\nthe runs in out/:\n  ' +
                         ('\n  '.join(runs) if runs else '(none yet)'))
    RUN = sys.argv[1]
    main()
