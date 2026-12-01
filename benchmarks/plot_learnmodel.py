# plot_learnmodel.py - line plots of the LearnModel times that benchmarks/bench_learnmodel.py writes to a CSV file.
#
# Run from the repository root:
#   python3 benchmarks/plot_learnmodel.py results.csv [more.csv ...] outputdir
# for example
#   python3 benchmarks/plot_learnmodel.py benchmarks/results/learnmodel.csv benchmarks/results
# Writes these .png files (one set per machine when the CSV files hold several, the CPU model in the file name):
#   learnmodel_threads      time against threads (-p) on all chromosomes, with the one-thread runs as reference lines
#   learnmodel_chromosomes  time against the number of chromosomes (-p with one thread per chromosome)
#   learnmodel_states       time against the number of states, on all chromosomes
#   learnmodel_images       time against threads with the images rewritten every iteration, as the pipeline runs
#   learnmodel_speedup      the speedup of the tensor versions (Java and numba) over Java on the three axes above
# The times are wall times of the whole command: start-up, loading, every EM iteration and its output files.
# A plot, or a line, whose runs are missing from the CSV files is skipped.

import csv
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

NUMSTATES = 8    # states of the thread and chromosome plots (else the most common number in the CSV)

# one colour per program, the same in every plot: the baselines in greys (Java dark, the port light), the tensor
# formulation in Java in orange, in Python in blue (numba) and light blue (NumPy).
# Line style: solid = -p (multicore), dashed = one thread.
COLOR = {'java': '#666666', 'tensor-java': '#f47230', 'port-numba': '#a3a3a3', 'tensor-numpy': '#84b9f3',
         'tensor-numba': '#257de0'}
NAME = {'java': 'Java', 'tensor-java': 'Tensor Java', 'port-numba': 'Port numba', 'tensor-numpy': 'Tensor NumPy',
        'tensor-numba': 'Tensor numba'}
ORDER = ['java', 'tensor-java', 'port-numba', 'tensor-numpy', 'tensor-numba']
# the tensor versions whose speedup over Java the titles and the speedup plot give
TENSORS = ['tensor-java', 'tensor-numba']
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
KEY = ('machine', 'program', 'multicore', 'threads', 'chromosomes', 'states', 'images')


def loadRows(szfiles):
    # rows of all files; a run measured twice keeps its last row
    rows = {}
    for szfile in szfiles:
        with open(szfile) as f:
            for row in csv.DictReader(f):
                row['multicore'] = row['multicore'] == 'True'
                row['images'] = row['images'] == 'True'
                for szfield in ('threads', 'chromosomes', 'bins', 'states', 'iterations'):
                    row[szfield] = int(row[szfield])
                for szfield in ('train_s', 'wall_s'):
                    row[szfield] = float(row[szfield])
                rows[tuple(row[szfield] for szfield in KEY)] = row
    return list(rows.values())


def seconds(dvalue):
    return '%.1f s' % dvalue if dvalue < 100 else '%.0f s' % dvalue


def seriesLabel(program, bmulticore, szmulticore='-p'):
    return '%s, %s' % (NAME[program], szmulticore if bmulticore else '1 thread')


def style(ax, bspeedup=False):
    # recessive frame: hairline axes, horizontal gridlines only, secondary ink for ticks
    for szside in ('top', 'right'):
        ax.spines[szside].set_visible(False)
    for szside in ('left', 'bottom'):
        ax.spines[szside].set_color(AXIS)
        ax.spines[szside].set_linewidth(0.8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9, length=0, pad=6)


def logAxis(ax, values):
    # log scale, ticks at 1-2-5 steps in plain numbers
    dmin, dmax = min(values) / 1.3, max(values) * 1.3
    ax.set_yscale('log')
    ax.set_ylim(dmin, dmax)
    ticks = [dstep * 10.0 ** nexp for nexp in range(-2, 5) for dstep in (1, 2, 5) if dmin <= dstep * 10.0 ** nexp <= dmax]
    if len(ticks) < 3:
        # a narrow range: finer steps
        ticks = [dstep * 10.0 ** nexp for nexp in range(-2, 5) for dstep in (1, 1.5, 2, 3, 5, 7)
                 if dmin <= dstep * 10.0 ** nexp <= dmax]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(['%g' % dtick for dtick in ticks])


def endLabels(ax, items, fontsize=8.5):
    # (x, y, text) at line ends: each label right of its point, moved apart vertically (with a leader) when needed
    dpi = ax.figure.dpi
    points = [ax.transData.transform((dx, dy)) for dx, dy, _ in items]
    order = sorted(range(len(items)), key=lambda i: points[i][1])
    dgap = (fontsize + 3) * dpi / 72
    placed = []
    for i in order:
        placed.append(max(points[i][1], placed[-1] + dgap) if placed else points[i][1])
    for i, dplaced in zip(order, placed):
        dx, dy, sztext = items[i]
        doffset = (dplaced - points[i][1]) * 72 / dpi
        ax.annotate(sztext, xy=(dx, dy), xytext=(8, doffset), textcoords='offset points', ha='left', va='center',
                    fontsize=fontsize, color=INK, annotation_clip=False,
                    arrowprops=None if abs(doffset) < 1 else dict(arrowstyle='-', color=AXIS, lw=0.6, shrinkA=0,
                                                                   shrinkB=4))


def frame(sztitle, szsubtitle, ncols=1):
    # figure with the title (the finding), a subtitle (the settings) and room for a legend and the end labels
    fig, axes = plt.subplots(1, ncols, figsize=(7.6 if ncols == 1 else 11, 5.0), dpi=150, squeeze=False,
                             sharey=ncols > 1)
    fig.subplots_adjust(left=0.09, right=0.82 if ncols == 1 else 0.93, top=0.77, bottom=0.13,
                        wspace=0.32)
    fig.text(0.09, 0.97, sztitle, fontsize=12, color=INK, weight='semibold', ha='left', va='top')
    fig.text(0.09, 0.915, szsubtitle, fontsize=9, color=INK2, ha='left', va='top')
    return fig, list(axes[0])


def legend(fig, handles):
    # three columns, four when there are more than six entries
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.085, 0.885), ncol=4 if len(handles) > 6 else 3,
               frameon=False, fontsize=8.5, labelcolor=INK2, handlelength=2.8, columnspacing=1.6)


def handle(program, bmulticore, szlabel):
    return Line2D([], [], color=COLOR[program], linewidth=1.8, linestyle='-' if bmulticore else (0, (4, 2.5)),
                  marker='o', markersize=6, markeredgecolor='white', markeredgewidth=1.2, label=szlabel)


def drawLine(ax, program, bmulticore, points):
    xs, ys = zip(*sorted(points))
    ax.plot(xs, ys, color=COLOR[program], linewidth=1.8, linestyle='-' if bmulticore else (0, (4, 2.5)),
            marker='o', markersize=6, markeredgecolor='white', markeredgewidth=1.2, solid_capstyle='round',
            dash_capstyle='round', zorder=3)
    return xs[-1], ys[-1]


def describe(rows, bimages=None):
    # the settings shared by the runs of a plot, for its subtitle
    iterations = sorted({row['iterations'] for row in rows})
    sziterations = '%d EM iterations' % iterations[0] if len(iterations) == 1 else \
        '%d-%d EM iterations' % (iterations[0], iterations[-1])
    szimages = '' if bimages is None else (' · images every iteration' if bimages else ' · no images')
    return '%s%s · a core per thread · %s' % (sziterations, szimages, rows[0]['machine'].split(' w/ ')[0])


def threadsPlot(rows, nchromosomes, numstates, bimages, szname, szoutdir):
    # time against threads: -p lines, one-thread runs as dashed reference lines across the axis
    sel = [row for row in rows if row['chromosomes'] == nchromosomes and row['states'] == numstates
           and row['images'] == bimages]
    multi = {program: [(row['threads'], row['wall_s']) for row in sel if row['program'] == program and row['multicore']]
             for program in ORDER}
    single = {program: row['wall_s'] for row in sel for program in ORDER
              if row['program'] == program and not row['multicore']}
    if not multi['java'] or not any(multi[program] for program in TENSORS):
        return
    nmax = max(n for points in multi.values() for n, _ in points)
    java = dict(multi['java']).get(nmax)
    parts = ['%s %s (%.1f×)' % (NAME[program], seconds(dict(multi[program])[nmax]), java / dict(multi[program])[nmax])
             for program in TENSORS if java and nmax in dict(multi[program])]
    sztitle = ('%s %d threads: Java %s, %s' % ('With the images, on' if bimages else 'On', nmax, seconds(java),
                                                 ', '.join(parts)) if parts else 'LearnModel time against threads')
    szsubtitle = '%d chromosomes (%.2fM bins), %d states · %s' % (
        nchromosomes, sel[0]['bins'] / 1e6, numstates, describe(sel, bimages))
    fig, (ax,) = frame(sztitle, szsubtitle)
    style(ax)
    values = [y for points in multi.values() for _, y in points] + list(single.values())
    logAxis(ax, values)
    ax.set_xlim(0.85, nmax + 0.15)
    ax.xaxis.set_major_locator(FixedLocator(range(1, nmax + 1)))
    ax.set_xlabel('Threads (-p), one chromosome each', color=INK2, fontsize=9.5)
    ax.set_ylabel('LearnModel wall time (s, log scale)', color=INK2, fontsize=9.5)
    handles, labels = [], []
    for program in ORDER:
        if program in single:
            # measured on one thread: a dashed line across the axis, the dot where it was measured
            ax.plot([1, nmax], [single[program]] * 2, color=COLOR[program], linewidth=1.4,
                    linestyle=(0, (4, 2.5)), dash_capstyle='round', zorder=2)
            ax.plot([1], [single[program]], 'o', color=COLOR[program], markersize=6, markeredgecolor='white',
                    markeredgewidth=1.2, zorder=3)
            labels.append((nmax, single[program], seconds(single[program])))
            handles.append(handle(program, False, seriesLabel(program, False)))
        if multi[program]:
            dx, dy = drawLine(ax, program, True, multi[program])
            labels.append((dx, dy, seconds(dy)))
            handles.append(handle(program, True, seriesLabel(program, True)))
    legend(fig, handles)
    endLabels(ax, labels)
    save(fig, szoutdir, szname)


def axisPlot(rows, szaxis, fixed, szname, szoutdir):
    # time against chromosomes or states: one-thread runs dashed, -p runs solid (most threads measured at each x)
    sel = [row for row in rows if not row['images'] and all(row[szfield] == nvalue for szfield, nvalue in fixed.items())]
    xs = sorted({row[szaxis] for row in sel})
    if len(xs) < 2:
        return
    fig, (ax,) = frame('', '')
    style(ax)
    handles, labels, values = [], [], []
    lines = {}
    for program in ORDER:
        for bmulticore in (False, True):
            best = {}
            for row in sel:
                if row['program'] == program and row['multicore'] == bmulticore:
                    if row[szaxis] not in best or row['threads'] > best[row[szaxis]]['threads']:
                        best[row[szaxis]] = row
            if len(best) < 2:
                continue
            points = [(nx, best[nx]['wall_s']) for nx in sorted(best)]
            lines[program, bmulticore] = dict(points)
            values += [dy for _, dy in points]
            szlabel = seriesLabel(program, bmulticore, '-p, one thread per chromosome' if szaxis == 'chromosomes'
                                  else '-p, %d threads' % max(row['threads'] for row in best.values()))
            handles.append(handle(program, bmulticore, szlabel))
    if ('java', True) not in lines or not any((program, True) in lines for program in TENSORS):
        plt.close(fig)
        return
    logAxis(ax, values)
    ax.set_xlim(xs[0] - 0.04 * (xs[-1] - xs[0]), xs[-1] + 0.04 * (xs[-1] - xs[0]))
    for (program, bmulticore), points in lines.items():
        dx, dy = drawLine(ax, program, bmulticore, points.items())
        labels.append((dx, dy, seconds(dy)))
    # speedup of each tensor version over Java, on one thread and with -p, over the whole axis
    spans = []
    for program in TENSORS:
        ratios = [lines['java', bmulticore][nx] / lines[program, bmulticore][nx] for bmulticore in (False, True)
                  for nx in xs if nx in lines.get(('java', bmulticore), {}) and nx in lines.get((program, bmulticore), {})]
        if ratios:
            spans.append('%s %.1f-%.1f×' % (NAME[program], min(ratios), max(ratios)))
    ax.xaxis.set_major_locator(FixedLocator(xs))
    if szaxis == 'chromosomes':
        bins = {row['chromosomes']: row['bins'] for row in sel}
        ax.set_xticklabels(['%d\n%.2fM bins' % (nx, bins[nx] / 1e6) for nx in xs])
        ax.set_xlabel('Chromosomes (the first ones by name)', color=INK2, fontsize=9.5)
        sztitle = 'Speedup over Java from 1 to %d chromosomes: %s' % (xs[-1], ', '.join(spans))
        szsubtitle = '%d states · %s' % (fixed['states'], describe(sel, False))
    else:
        ax.set_xlabel('States', color=INK2, fontsize=9.5)
        sztitle = 'Speedup over Java from %d to %d states: %s' % (xs[0], xs[-1], ', '.join(spans))
        szsubtitle = '%d chromosomes (%.2fM bins) · %s' % (fixed['chromosomes'], sel[0]['bins'] / 1e6,
                                                               describe(sel, False))
    fig.texts[0].set_text(sztitle)
    fig.texts[1].set_text(szsubtitle)
    ax.set_ylabel('LearnModel wall time (s, log scale)', color=INK2, fontsize=9.5)
    legend(fig, handles)
    endLabels(ax, labels)
    save(fig, szoutdir, szname)


def speedupPlot(rows, nchromosomes, numstates, szname, szoutdir):
    # Java time / tensor time, same settings, on the three axes; colour = tensor version, dashed = one thread,
    # solid = -p
    sel = [row for row in rows if not row['images']]
    runs = {(row['program'], row['multicore'], row['threads'], row['chromosomes'], row['states']): row['wall_s']
            for row in sel}
    panels = []
    for szaxis, szxlabel in (('threads', 'Threads (-p)'), ('chromosomes', 'Chromosomes'), ('states', 'States')):
        lines = {}
        for (program, bmulticore, nthreads, nchrom, nstates), dwall in runs.items():
            if program != 'java':
                continue
            if szaxis == 'threads' and (nchrom, nstates) != (nchromosomes, numstates):
                continue
            if szaxis == 'chromosomes' and nstates != numstates:
                continue
            if szaxis == 'states' and nchrom != nchromosomes:
                continue
            if szaxis != 'threads' and bmulticore and nthreads != max(
                    k[2] for k in runs if k[0] == 'java' and k[1] and k[3] == nchrom and k[4] == nstates):
                continue
            if szaxis == 'threads' and not bmulticore:
                continue
            for program in TENSORS:
                dtensor = runs.get((program, bmulticore, nthreads, nchrom, nstates))
                if dtensor:
                    nx = {'threads': nthreads, 'chromosomes': nchrom, 'states': nstates}[szaxis]
                    lines.setdefault((program, bmulticore), {})[nx] = dwall / dtensor
        if any(len(points) > 1 for points in lines.values()):
            panels.append((szaxis, szxlabel, lines))
    if not panels:
        return
    spans, ratios = [], []
    for program in TENSORS:
        mine = [dratio for _, _, lines in panels for (tprogram, _), points in lines.items() if tprogram == program
                for dratio in points.values()]
        if mine:
            spans.append('%s %.1f-%.1f×' % (NAME[program], min(mine), max(mine)))
            ratios += mine
    sztitle = 'End to end, speedup over Java: ' + ', '.join(spans)
    szsubtitle = 'Java time / tensor time, same settings · %s' % describe(sel, False)
    fig, axes = frame(sztitle, szsubtitle, ncols=len(panels))
    handles = [handle(program, bmulticore, seriesLabel(program, bmulticore, '-p (most threads measured)'))
               for program in TENSORS for bmulticore in (False, True)
               if any((program, bmulticore) in lines for _, _, lines in panels)]
    for ax, (szaxis, szxlabel, lines) in zip(axes, panels):
        style(ax)
        ax.set_ylim(0, max(ratios) * 1.2)
        ax.axhline(1, color=AXIS, linewidth=0.8, zorder=1)
        xs = sorted({nx for points in lines.values() for nx in points})
        ax.set_xlim(xs[0] - 0.08 * (xs[-1] - xs[0]), xs[-1] + 0.08 * (xs[-1] - xs[0]))
        ax.xaxis.set_major_locator(FixedLocator(xs))
        ax.set_xlabel(szxlabel, color=INK2, fontsize=9.5)
        labels = []
        for (program, bmulticore), points in sorted(lines.items()):
            if len(points) > 1:
                dx, dy = drawLine(ax, program, bmulticore, points.items())
                labels.append((dx, dy, '%.1f×' % dy))
        endLabels(ax, labels)
    axes[0].set_ylabel('Speedup over Java (×)', color=INK2, fontsize=9.5)
    axes[0].annotate('same speed', xy=(axes[0].get_xlim()[0], 1), xytext=(4, 4), textcoords='offset points',
                     fontsize=8, color=INK2)
    legend(fig, handles)
    save(fig, szoutdir, szname)


def save(fig, szoutdir, szname):
    szfile = os.path.join(szoutdir, szname + '.png')
    fig.savefig(szfile, dpi=200, facecolor='white', bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)
    print('wrote ' + szfile)


def main(szfiles, szoutdir):
    os.makedirs(szoutdir, exist_ok=True)
    rows = loadRows(szfiles)
    machines = sorted({row['machine'] for row in rows})
    for szmachine in machines:
        mrows = [row for row in rows if row['machine'] == szmachine]
        szsuffix = '' if len(machines) == 1 else '_' + re.sub('[^a-z0-9]+', '-', szmachine.lower()).strip('-')[:40]
        nchromosomes = max(row['chromosomes'] for row in mrows)
        statecounts = [row['states'] for row in mrows]
        numstates = NUMSTATES if NUMSTATES in statecounts else max(set(statecounts), key=statecounts.count)
        threadsPlot(mrows, nchromosomes, numstates, False, 'learnmodel_threads' + szsuffix, szoutdir)
        axisPlot(mrows, 'chromosomes', {'states': numstates}, 'learnmodel_chromosomes' + szsuffix, szoutdir)
        axisPlot(mrows, 'states', {'chromosomes': nchromosomes}, 'learnmodel_states' + szsuffix, szoutdir)
        threadsPlot(mrows, nchromosomes, numstates, True, 'learnmodel_images' + szsuffix, szoutdir)
        speedupPlot(mrows, nchromosomes, numstates, 'learnmodel_speedup' + szsuffix, szoutdir)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit('usage: python3 benchmarks/plot_learnmodel.py results.csv [more.csv ...] outputdir')
    main(sys.argv[1:-1], sys.argv[-1])
