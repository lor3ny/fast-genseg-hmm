# plot_pipeline.py - the end-to-end time of every version that run_pipeline.sh ran, as a grid of bar plots:
#   rows     "Sequential chromosomes": the versions on one thread (and 2p-tensor-java, on 2 threads inside each
#            chromosome, when its section runs); "Parallel, 4 threads": ChromHMM's own parallel
#            training (java-p4, one chromosome per thread, -p 4) and the versions on 4 threads: those with 4 OpenMP
#            threads inside each chromosome (folder names ending in -omp) and the -p 4 ones (ending in -p4).
#            A row shows only when one of its versions ran.
#   columns  without the images (out/no-images/), then with them (out/with-images/)
# One bar per version, split into its three steps (binarization, training, segmentation), labelled with its time and
# its speedup over the baseline of its row in the same column: the original ChromHMM (java) on one thread for the
# first row, the original ChromHMM on 4 threads (java-p4) for the second, always, also for the -omp versions.
# Saved as out/end_to_end.png.
# In each row the versions go from the fastest without images (top) to the slowest; below a dotted line come the
# baselines (the Python port, then the original ChromHMM, always the bottom bar).
# Under the title it describes the input, read from input/ and from the binary files in out/: the mark and cell
# names of input/cellmarkfiletable.txt, the chromosomes and their bins, and the alignment the BAM files were cut
# from (from their samtools header).
# It also prints the times, and whether each version's segmentation is identical to that of the original ChromHMM
# trained the same way: java for the versions that keep ChromHMM's default incremental EM (the -omp ones too),
# java-p4 for the -p 4 versions (standard Baum-Welch, a slightly different model).
#
# Run from the repository root, after run_pipeline.sh:   python3 plot_pipeline.py

import filecmp
import glob
import gzip
import os
import struct

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = 'out'
INPUT = 'input'
# the two runs of every version, side by side: without the images on the left
VARIANTS = [('no-images', 'without images (-noimage)'), ('with-images', 'with images')]
# the rows: the versions on one thread, and the versions on 4 threads with ChromHMM's own parallel training (-p 4)
GROUPS = [('single', 'Sequential chromosomes'), ('p4', 'Parallel, 4 threads')]
# each row's original ChromHMM, the baseline of its speedups
ORIGINAL = {'single': 'java', 'p4': 'java-p4'}
# below the dotted line, in this order: the baselines, the original ChromHMM last
BASELINES = {'single': ['port-python', 'port-numba', 'java'], 'p4': ['java-p4']}
# versions of another row shown again in a row, for comparison
SHARED = {}
NAME = {'java': 'Original ChromHMM (Java)', 'java-p4': 'Original ChromHMM (Java, -p 4)',      # other versions: folder
        '2p-tensor-java': '2p-tensor-java (2 threads)'}
# the versions in the order of run_pipeline.sh; any other folder with times comes after them
ORDER = ['java', 'java-p4', 'port-python', 'port-numba', 'tensor-numpy', 'tensor-numba', 'tensor-numba-p4',
         'tensor-java', 'tensor-java-p4', '2p-tensor-java', 'tensor-cpp', 'tensor-cpp-omp', 'tensor-cpp-blas', 'tensor-cpp-blas-omp',
         'tensor-cuda']
STEPS = [('binarize', 'Binarization'), ('learnmodel', 'Training'), ('segmentation', 'Segmentation')]
COLOR = {'binarize': '#257de0', 'learnmodel': '#f47230', 'segmentation': '#00b894'}
INK, GRID = '#000000', '#e7e7e7'    # text, frames and dividers in black; light vertical gridlines


def groupOf(szversion):
    # 4 threads: ChromHMM's -p 4 (folder names ending in -p4) and 4 OpenMP threads inside each chromosome (-omp)
    return 'p4' if szversion.endswith(('-p4', '-omp')) else 'single'


def segmentationReference(szversion):
    # the original ChromHMM trained the same way: -p 4 is standard Baum-Welch, everything else (-omp included)
    # ChromHMM's default incremental EM
    return 'java-p4' if szversion.endswith('-p4') else 'java'


def readTime(szvariant, szversion, szstep):
    # last line of the time file (GNU time puts a note above it when the command failed)
    szfile = os.path.join(OUT, szvariant, szversion, 'time_%s.txt' % szstep)
    if not os.path.exists(szfile):
        return None
    with open(szfile) as f:
        return float(f.read().split()[-1])


def segmentations(szvariant, szversion):
    # the segmentation files of a version (one per cell: <cell>_<states>_segments.bed)
    return sorted(glob.glob(os.path.join(OUT, szvariant, szversion, 'segmentation', '*_segments.bed')))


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


def describeInput():
    # two lines on the input: mark and cell names, chromosomes and bins; which alignment each chromosome comes from
    # the table of the last run (only its chromosomes, see run_pipeline.sh), or the whole input before any run
    sztable = os.path.join(OUT, 'cellmarkfiletable.txt')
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
    for szbinary in sorted(glob.glob(os.path.join(OUT, '*', '*', 'binary'))):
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
        szdir = os.path.join(OUT, szvariant)
        folders = sorted(d for d in os.listdir(szdir) if os.path.isdir(os.path.join(szdir, d))) if os.path.isdir(szdir) else []
        for szversion in [v for v in ORDER if v in folders] + [v for v in folders if v not in ORDER]:
            steps = {s: readTime(szvariant, szversion, s) for s, _ in STEPS}
            if all(t is not None for t in steps.values()):
                times.setdefault(szvariant, {})[szversion] = steps
    variants = [(v, szlabel) for v, szlabel in VARIANTS if v in times]
    if not variants:
        raise SystemExit('no complete run in %s/: run run_pipeline.sh first' % OUT)
    total = {v: {szversion: sum(steps.values()) for szversion, steps in times[v].items()} for v, _ in variants}

    # the versions of each row, the same order in both columns: fastest first by the time without images (else
    # with), then the baselines
    def key(szversion):
        return next(total[v][szversion] for v in ('no-images', 'with-images') if v in total and szversion in total[v])
    allversions = list(dict.fromkeys(szversion for v, _ in variants for szversion in times[v]))
    rows = []
    for szgroup, szgrouplabel in GROUPS:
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

    lines = describeInput()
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
            ax.set_yticklabels([NAME.get(v, v) for v in versions] if ncolumn == 0 else [])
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
    szfile = os.path.join(OUT, 'end_to_end.png')
    fig.savefig(szfile, dpi=200, facecolor='white', bbox_inches='tight', pad_inches=0.15)
    print('\nwrote ' + szfile)


if __name__ == '__main__':
    main()
