# plot_pipeline.py - the end-to-end time of every version that run_pipeline.sh ran, with and without the images:
# two bar plots side by side (out/with-images/ and out/no-images/), one bar per version split into its three steps
# (binarization, training, segmentation), each labelled with its time and its speedup over the original ChromHMM
# of the same plot. Saved as out/end_to_end.png.
# Both plots list the versions in the same order, from the fastest without images (top) to the slowest; below a
# dotted line come the baselines, the Python port and, always the bottom bar, the original ChromHMM (java).
# Under the title it describes the input, read from input/ and from the binary files in out/: the mark and cell
# names of input/cellmarkfiletable.txt, the chromosomes and their bins, and the alignment the BAM files were cut
# from (from their samtools header).
# It also prints the times, and whether each version's segmentation is identical to Java's (java for the default
# training, java-p4 for the versions trained with -p 4, in the same variant).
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
# the two runs of every version, side by side
VARIANTS = [('with-images', 'With images'), ('no-images', 'Without images (-noimage)')]
# the versions in the order of run_pipeline.sh; any other folder with times comes after them
ORDER = ['java', 'java-p4', 'port-python', 'port-numba', 'tensor-numpy', 'tensor-numba', 'tensor-numba-p4',
         'tensor-java', 'tensor-java-p4']
STEPS = [('binarize', 'Binarization'), ('learnmodel', 'Training'), ('segmentation', 'Segmentation')]
COLOR = {'binarize': '#257de0', 'learnmodel': '#f47230', 'segmentation': '#00b894'}
INK, GRID = '#000000', '#e7e7e7'    # text, frames and dividers in black; light vertical gridlines
ORIGINAL = 'java'
NAME = {ORIGINAL: 'Original ChromHMM (Java)'}    # names in the plot; the other versions keep their folder's
# below the dotted line, in this order: the baselines, the original ChromHMM last
BASELINES = ['port-python', 'port-numba', ORIGINAL]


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


def describeInput():
    # two lines on the input: mark and cell names, chromosomes and bins; which alignment each chromosome comes from
    with open(os.path.join(INPUT, 'cellmarkfiletable.txt')) as f:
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
    lines = ['Input: mark%s %s, cell%s %s · %d chromosomes (%s), %.2fM bins' % (
        's' if len(marks) > 1 else '', ', '.join(marks), 's' if len(cells) > 1 else '', ', '.join(cells),
        len(chromosomes), ', '.join(chromosomes), nbins / 1e6)]
    for szsource, regions in sources.items():
        lines.append('%s taken from %s' % (', '.join(sorted(set(regions))), szsource))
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

    # one order for both plots: fastest first by the time without images (else with), then the baselines
    versions = list(dict.fromkeys(szversion for v, _ in variants for szversion in times[v]))

    def key(szversion):
        return next(total[v][szversion] for v in ('no-images', 'with-images') if v in total and szversion in total[v])
    versions = sorted((v for v in versions if v not in BASELINES), key=key) + [v for v in BASELINES if v in versions]

    lines = describeInput()
    print('\n'.join(lines))
    for szvariant, szlabel in variants:
        print('\n%s\n%-18s %12s %10s %14s %10s %9s   %s' % (szlabel, 'version', 'binarize (s)', 'train (s)',
                                                          'segment (s)', 'total (s)', 'speedup', 'segmentation'))
        for szversion in versions:
            if szversion not in times[szvariant]:
                continue
            steps = times[szvariant][szversion]
            szreference = 'java-p4' if szversion.endswith('-p4') else 'java'
            beds, refbeds = segmentations(szvariant, szversion), segmentations(szvariant, szreference)
            if szversion == szreference:
                szsame = 'reference'
            elif beds and [os.path.basename(f) for f in beds] == [os.path.basename(f) for f in refbeds]:
                bsame = all(filecmp.cmp(a, b, shallow=False) for a, b in zip(beds, refbeds))
                szsame = ('identical to ' if bsame else 'DIFFERS from ') + szreference
            else:
                szsame = '-'
            dspeedup = total[szvariant][ORIGINAL] / total[szvariant][szversion] if ORIGINAL in total[szvariant] else 0
            print('%-18s %12.1f %10.1f %14.1f %10.1f %8.1fx   %s' % (
                szversion, steps['binarize'], steps['learnmodel'], steps['segmentation'], total[szvariant][szversion],
                dspeedup, szsame))

    # the two plots side by side, same versions top to bottom and same time axis; the title, the input (one line
    # each) and the legend above them, placed in inches from the top
    dwidth = 6.2 * len(variants) + 1.8
    dheight = 1.45 + 0.2 * len(lines) + 0.42 * len(versions)
    fig, axes = plt.subplots(1, len(variants), figsize=(dwidth, dheight), dpi=150, sharey=True, sharex=True,
                             squeeze=False)
    axes = list(axes[0])
    fig.subplots_adjust(left=1.9 / dwidth, right=0.97, wspace=0.08, top=1 - (1.3 + 0.2 * len(lines)) / dheight,
                        bottom=0.55 / dheight)
    dmax = max(t for v, _ in variants for t in total[v].values())
    nbaselines = sum(v in BASELINES for v in versions)
    for ax, (szvariant, szlabel) in zip(axes, variants):
        for nrow, szversion in enumerate(versions):
            if szversion not in times[szvariant]:
                continue
            dleft = 0.0
            for szstep, _ in STEPS:
                ax.barh(nrow, times[szvariant][szversion][szstep], left=dleft, height=0.55, color=COLOR[szstep],
                        edgecolor='white', linewidth=1.5)
                dleft += times[szvariant][szversion][szstep]
            # the time, and the speedup over the original ChromHMM of this plot
            sztext = '  %.1f s' % dleft
            if szversion != ORIGINAL and ORIGINAL in total[szvariant]:
                sztext += '  (%.1f×)' % (total[szvariant][ORIGINAL] / dleft)
            ax.text(dleft, nrow, sztext, va='center', ha='left', fontsize=9, color=INK)
        if 0 < nbaselines < len(versions):
            # a dotted line between the other versions and the baselines
            ax.axhline(len(versions) - nbaselines - 0.5, color=INK, linestyle=(0, (1, 2.5)), linewidth=1)
        ax.set_title(szlabel, loc='left', fontsize=10.5, color=INK, pad=8)
        ax.set_xlim(0, dmax * 1.3)
        ax.set_xlabel('Wall time, s', color=INK, fontsize=9.5)
        for szside in ('top', 'right', 'left', 'bottom'):
            ax.spines[szside].set_color(INK)
            ax.spines[szside].set_linewidth(0.8)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK, labelsize=9)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(range(len(versions)))
    axes[0].set_yticklabels([NAME.get(v, v) for v in versions])
    axes[0].set_ylim(len(versions) - 0.5, -0.5)

    fig.text(0.01, 1 - 0.18 / dheight, 'End-to-End Execution of ChromHMM Versions', fontsize=12.5,
             weight='semibold', color=INK, va='top')
    for nline, szline in enumerate(lines):
        fig.text(0.01, 1 - (0.52 + 0.2 * nline) / dheight, szline, fontsize=9, color=INK, va='top')
    fig.legend(handles=[Patch(color=COLOR[s], label=n) for s, n in STEPS] +
               [Patch(color='none', label='(×) speedup over the original ChromHMM')],
               loc='upper left', bbox_to_anchor=(0.005, 1 - (0.55 + 0.2 * len(lines)) / dheight), ncol=4,
               frameon=False, fontsize=9, labelcolor=INK, handlelength=1.6)
    szfile = os.path.join(OUT, 'end_to_end.png')
    fig.savefig(szfile, dpi=200, facecolor='white', bbox_inches='tight', pad_inches=0.15)
    print('\nwrote ' + szfile)


if __name__ == '__main__':
    main()
