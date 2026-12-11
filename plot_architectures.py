# plot_architectures.py - the end-to-end time of the paper's versions on several machines, as one figure for one
# column of the two-column ACM format (241 pt wide, so the fonts keep their size when the figure is included with
# width=\linewidth). Give it the run folders of run_pipeline.sh
# (out/<name>_<input>_<date>_<time>/), one or more per machine:
#   python3 plot_architectures.py out/ryzen_ai_9_hx_370_1mark_2026-12-09_16-12-09 out/xeon8460_1mark_2026-12-11_10-58-58
# Saves out/architectures.png (600 dpi) and prints the times.
#
# Two panels side by side, one thread and the run's threads or a GPU (PANELS), with horizontal bars. One block of
# rows per machine, in the order of the command line, under the machine's name; in each panel one bar per version
# that ran there, the baseline on top (the GPU versions only on a machine with a GPU, whose name then follows the
# CPU's). Each bar is split into the three steps of the pipeline, binarization on the left, training, segmentation on
# the right (from no-images/<version>/time_<step>.txt). After each bar is its speedup over the baseline of the same
# machine and panel (BASE-JAVA on one thread, BASE-JAVA-P on the run's threads); after the baseline, its total time.
# Runs of the same machine (same CPU, GPU and threads in machine.txt) are merged: every time is the median of the
# runs, and a whisker on the bar spans the fastest to the slowest total.
#
# Colors are readable with color-vision deficiencies and in grayscale. The large training block takes the paper's
# light teal (brickbg). Binarization and segmentation are thin slivers, too thin for the paper's light colors, so
# they take darker shades of its purple and blue. Every pair of the three differs by at least 20 (OKLab distance x100,
# 8 suffices) with normal vision and simulated protanopia, deuteranopia and tritanopia, and by 0.2 in lightness.

import glob
import os
import re
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

OUTPUT = os.path.join('out', 'architectures.png')
VARIANT = 'no-images'                # the paper's runs: training without ChromHMM's per-iteration images
# the panels: (title, [(folder of run_pipeline.sh, name in the paper)]), the baseline of the speedups first
PANELS = [('One thread', [('java', 'BASE-JAVA'), ('tensor-java', 'TENS-JAVA'), ('tensor-cpp', 'TENS-CPP'),
                          ('tensor-cpp-blas', 'TENS-CPP-BLAS')]),
          ('{threads} threads or a GPU', [('java-p', 'BASE-JAVA-P'), ('tensor-cpp-omp', 'TENS-CPP'),
                                          ('tensor-cpp-blas-omp', 'TENS-CPP-BLAS'), ('tensor-cuda', 'TENS-GPU'),
                                          ('tensor-cuda-p', 'TENS-GPU-P')])]
STEPS = [('binarize', 'Binarization', '#7B1FA2'),      # purple 700, a darker shade of the paper's transbg
         ('learnmodel', 'Training', '#B2DFDB'),        # the paper's brickbg
         ('segmentation', 'Segmentation', '#2196F3')]  # blue 500, a darker shade of the paper's initbg
# short names of the machines, by the cpu name of machine.txt; any other machine shows its CPU model. A machine with
# a GPU adds the short name of its GPU, by the gpu name of machine.txt (or its GPU model)
MACHINES = {'ryzen_ai_9_hx_370': 'Ryzen AI 9 HX 370', 'xeon8460': 'Xeon 8460Y+', 'xeon8460y': 'Xeon 8460Y+',
            'xeon8460y-excl': 'Xeon 8460Y+', 'xeon8460y-shared': 'Xeon 8460Y+', 'ryzen7-4800h': 'Ryzen 7 4800H',
            'epyc7452': 'EPYC 7452'}
GPUS = {'h100': 'H100', 'rtx3060-laptop': 'RTX 3060 Laptop'}
GRID = '#e7e7e7'

# layout, in points
WIDTH = 241.0                        # \columnwidth of the ACM two-column format
ROW = 7.0                            # height of the row of a bar
BAR = 0.72                           # bar height, in rows
EDGE = 0.3                           # rows between the frame and the first and last bars of a machine
TOP = 17.0                           # room for the legend and the titles of the panels
LINE = 7.0                           # height of a line of a machine's name, above its rows
GAP = 5.0                            # between a panel and the version names of the next one
BOTTOM = 18.0                        # room for the time axis under the last machine
FONT = 6.0


def readMachine(szrun):
    # the first block of the run's machine.txt ("key:  value" lines, up to the first empty line), as a dict
    machine = {}
    with open(os.path.join(szrun, 'machine.txt')) as f:
        for szline in f:
            match = re.match(r'([a-z ]+):\s+(.*)$', szline.rstrip('\n'))
            if not match:
                break
            machine[match.group(1)] = match.group(2).strip()
    return machine


def machineName(machine):
    # the short name, or the CPU model without the vendor, its marks and its number of cores; then its GPU, if any
    if machine.get('cpu name') in MACHINES:
        szname = MACHINES[machine['cpu name']]
    else:
        szmodel = machine.get('cpu model', machine.get('cpu name', '?')).split(',')[0]
        szmodel = re.sub(r'\((R|TM)\)| CPU| Processor| \d+-Core| w/ .*| with .*| @ .*', '', szmodel)
        szname = re.sub(r'^(AMD|Intel) ', '', re.sub(r'\s+', ' ', szmodel).strip())
    szgpu = machine.get('gpu name', '-')
    if szgpu != '-':
        szname += ' + ' + GPUS.get(szgpu, re.sub(r'^NVIDIA (GeForce )?', '', machine.get('gpu model', szgpu)))
    return szname


def readTime(szrun, szversion, szstep):
    # last line of the time file (GNU time puts a note above it when the command failed)
    szfile = os.path.join(szrun, VARIANT, szversion, 'time_%s.txt' % szstep)
    if not os.path.exists(szfile):
        return None
    with open(szfile) as f:
        return float(f.read().split()[-1])


def readMachines(runs):
    # the machines in the order of the command line, each with its runs merged: its name, threads and, for every
    # version that ran, the times of each run, the median time of each step and the fastest and slowest total
    machines = {}
    for szrun in runs:
        machine = readMachine(szrun)
        key = (machine.get('cpu name'), machine.get('gpu name'), machine.get('threads'))
        entry = machines.setdefault(key, {'name': machineName(machine), 'threads': machine.get('threads', '?'),
                                          'times': {}})
        for _, versions in PANELS:
            for szversion, _ in versions:
                steps = [readTime(szrun, szversion, szstep) for szstep, _, _ in STEPS]
                if all(t is not None for t in steps):
                    entry['times'].setdefault(szversion, []).append(steps)
    for entry in machines.values():
        entry['median'] = {v: [statistics.median(s) for s in zip(*runs)] for v, runs in entry['times'].items()}
        entry['spread'] = {v: (min(map(sum, runs)), max(map(sum, runs))) for v, runs in entry['times'].items()}
    return list(machines.values())


def printTimes(machines, szthreads):
    # the times, for the text of the paper
    nwidth = max(len(m['name']) for m in machines) + 2
    for sztitle, versions in PANELS:
        print('\n%s\n%-*s%-15s%5s%10s%10s%10s%10s%9s' % (sztitle.format(threads=szthreads), nwidth, 'machine',
                                                       'version', 'runs', 'binarize', 'train', 'segment', 'total',
                                                       'speedup'))
        for m in machines:
            dbase = sum(m['median'][versions[0][0]]) if versions[0][0] in m['median'] else None
            for szversion, szname in versions:
                if szversion in m['median']:
                    steps = m['median'][szversion]
                    print('%-*s%-15s%5d%10.1f%10.1f%10.1f%10.1f%9s' % (
                        nwidth, m['name'], szname, len(m['times'][szversion]), *steps, sum(steps),
                        '%.1fx' % (dbase / sum(steps)) if dbase else '-'))
            if not dbase:
                print('warning: no %s on %s: no speedups there' % (versions[0][1], m['name']))


def points(artist, renderer, axis):
    # the size of a drawn text along an axis (0 = x, 1 = y), in points
    extent = artist.get_window_extent(renderer)
    return (extent.width if axis == 0 else extent.height) * 72 / artist.figure.dpi


def drawBlock(fig, versions, m):
    # the bars of one machine in one panel, one row per version that ran there, top down, the version names on the
    # left and the label after each bar; a version that did not run there (e.g. without a GPU) leaves no row
    ax = fig.add_axes([0.1, 0.5, 0.3, 0.1])
    dbase = sum(m['median'][versions[0][0]]) if versions[0][0] in m['median'] else None
    block = {'ax': ax, 'labels': []}
    names = []
    for nversion, (szversion, szname) in enumerate(versions):
        if szversion not in m['median']:
            continue
        y = len(names)
        names.append(szname)
        # the steps from the left, then a black outline around the whole bar
        dtotal = 0.0
        for (_, _, szcolor), dtime in zip(STEPS, m['median'][szversion]):
            ax.barh(y, dtime, left=dtotal, height=BAR, color=szcolor, linewidth=0)
            dtotal += dtime
        ax.barh(y, dtotal, height=BAR, fill=False, edgecolor='black', linewidth=0.4)
        dlow, dhigh = m['spread'][szversion]
        bwhisker = len(m['times'][szversion]) > 1 and dhigh > dtotal
        if bwhisker:    # the spread of the runs, when it passes the end of the bar
            ax.errorbar(dlow, y, xerr=[[0], [dhigh - dlow]], color='black', elinewidth=0.5, capsize=1.2,
                        capthick=0.5)
        # the speedup over the baseline of this machine, or the total time of the baseline
        bspeedup = nversion > 0 and dbase
        dend, dafter = (dhigh, 3.0) if bwhisker else (dtotal, 1.5)    # points; farther from a whisker than a bar
        text = ax.annotate('%.1f×' % (dbase / dtotal) if bspeedup else '%.0f s' % dtotal, (dend, y),
                           xytext=(dafter, 0), textcoords='offset points', ha='left', va='center_baseline',
                           fontweight='bold' if bspeedup else 'normal')
        block['labels'].append((dend, dafter, text))
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    return block


def wrap(szname, dwidth, renderer, fig):
    # the name on as many lines as it needs to be at most dwidth points wide, breaking between words
    text = fig.text(0, 0, '')
    lines = []
    for szword in szname.split(' '):
        text.set_text(lines[-1] + ' ' + szword if lines else szword)
        if lines and points(text, renderer, 0) <= dwidth:
            lines[-1] += ' ' + szword
        else:
            lines.append(szword)
    text.remove()
    return '\n'.join(lines)


def main(runs):
    machines = readMachines(runs)
    threads = list(dict.fromkeys(m['threads'] for m in machines))
    szthreads = threads[0] if len(threads) == 1 else 'N'    # threads that differ: each machine says how many
    printTimes(machines, szthreads)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FONT, 'text.color': 'black',
                         'axes.edgecolor': 'black', 'axes.linewidth': 0.5, 'axes.labelcolor': 'black',
                         'xtick.color': 'black', 'ytick.color': 'black', 'xtick.major.size': 2,
                         'xtick.major.width': 0.5, 'xtick.major.pad': 1.5, 'ytick.major.size': 0,
                         'ytick.major.pad': 2, 'xtick.labelsize': FONT, 'ytick.labelsize': FONT})
    fig = plt.figure(figsize=(WIDTH / 72, 2), dpi=600)      # the size is set once the texts are measured
    renderer = fig.canvas.get_renderer()
    panels = [{'title': sztitle.format(threads=szthreads), 'threads': '{threads}' in sztitle,
               'blocks': [drawBlock(fig, versions, m) for m in machines]} for sztitle, versions in PANELS]
    fig.canvas.draw()

    # the widths: each panel has its version names on the left, then its bars, as wide in every panel
    for panel in panels:
        panel['names'] = max((points(t, renderer, 0) for b in panel['blocks'] for t in b['ax'].get_yticklabels()
                              if t.get_text()), default=0) + 2.5
    dleft = 0.5                                # the margins, 0.5 pt on the left and 1 pt on the right
    dplot = (WIDTH - dleft - sum(p['names'] for p in panels) - GAP * (len(panels) - 1) - 1) / len(panels)
    for panel in panels:
        panel['x'] = dleft + panel['names']    # the left edge of its bars
        dleft = panel['x'] + dplot + GAP

    # the end of each time axis: every label after a bar ends at least 2 pt before the frame
    for panel in panels:
        dend = max((dx * dplot / (dplot - 2 - dafter - points(text, renderer, 0))
                    for block in panel['blocks'] for dx, dafter, text in block['labels']), default=1.0)
        for block in panel['blocks']:
            block['ax'].set_xlim(0, dend)

    # the heights, top down: the legend and the titles; for every machine its name (wrapped to stay over the first
    # panel) and its rows, as many as in the panel where most of its versions ran; the time axis under the last one
    dy = TOP
    for nmachine, m in enumerate(machines):
        m['label'] = wrap(m['name'], panels[0]['x'] + dplot, renderer, fig)
        dy += 4.5 + (m['label'].count('\n') + 1) * LINE
        m['y'] = dy                                    # the top of its rows
        m['rows'] = max(len(p['blocks'][nmachine]['labels']) for p in panels)
        dy += (m['rows'] + 2 * EDGE) * ROW
    dheight = dy + BOTTOM
    fig.set_size_inches(WIDTH / 72, dheight / 72)

    def fy(dpoints):
        # from points below the top of the figure to figure coordinates
        return 1 - dpoints / dheight

    for panel in panels:
        for nmachine, (m, block) in enumerate(zip(machines, panel['blocks'])):
            ax = block['ax']
            dbox = (m['rows'] + 2 * EDGE) * ROW
            ax.set_position([panel['x'] / WIDTH, fy(m['y'] + dbox), dplot / WIDTH, dbox / dheight])
            ax.set_ylim(m['rows'] - 0.5 + EDGE, -0.5 - EDGE)
            if nmachine < len(machines) - 1:    # the time axis under the last machine only
                ax.tick_params(axis='x', bottom=False, labelbottom=False)
            else:
                ax.set_xlabel('Time (s)', labelpad=2)
        # the title, from the left edge of the version names
        fig.text((panel['x'] - panel['names']) / WIDTH, fy(TOP - 1), panel['title'], fontsize=FONT + 0.5,
                 fontweight='bold')
    for m in machines:
        # the name over the rows, and the threads over the panels on the run's threads when they differ
        fig.text(0.5 / WIDTH, fy(m['y'] - 1), m['label'], va='bottom', linespacing=1.15)
        for panel in panels:
            if panel['threads'] and len(threads) > 1:
                fig.text((panel['x'] - panel['names']) / WIDTH, fy(m['y'] - 1), 'N = %s' % m['threads'],
                         va='bottom')

    # the legend, on top, from the left margin
    fig.legend(handles=[Patch(facecolor=c, edgecolor='black', linewidth=0.4, label=n) for _, n, c in STEPS],
               loc='upper left', bbox_to_anchor=(0.5 / WIDTH, fy(0.5)), ncol=len(STEPS), frameon=False,
               handlelength=1.2, handleheight=0.9, handletextpad=0.4, columnspacing=1.5, borderaxespad=0, borderpad=0)
    fig.savefig(OUTPUT, dpi=600, facecolor='white')
    print('\nwrote %s (%.0f x %.0f pt)' % (OUTPUT, WIDTH, dheight))


if __name__ == '__main__':
    runs = sys.argv[1:]
    if not runs or not all(os.path.exists(os.path.join(r, 'machine.txt')) for r in runs):
        found = sorted(d for d in glob.glob(os.path.join('out', '*')) if os.path.exists(os.path.join(d, 'machine.txt')))
        raise SystemExit('usage: python3 plot_architectures.py <run folder> [<run folder> ...]\nthe runs in out/:\n  ' +
                         ('\n  '.join(found) if found else '(none yet)'))
    main(runs)
