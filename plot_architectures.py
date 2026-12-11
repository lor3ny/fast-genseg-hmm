# plot_architectures.py - the end-to-end time of the paper's versions on several machines, as one figure for one
# column of the two-column ACM format (241 pt wide, so the fonts keep their size when the figure is included with
# width=\linewidth). Give it the run folders of run_pipeline.sh
# (out/<name>_<input>_<date>_<time>/), one or more per machine:
#   python3 plot_architectures.py out/ryzen_ai_9_hx_370_1mark_2026-12-09_16-12-09 out/xeon8460_1mark_2026-12-11_10-58-58
# Saves out/architectures.png (600 dpi) and prints the times.
#
# Two panels, one thread and the run's threads (PANELS), side by side, or one above the other when the bars of
# three or more machines would not fit side by side. In each panel one group of vertical bars per machine, in the
# order of the command line, and one bar per version, the baseline first. Each bar is split into the three steps of
# the pipeline, binarization at the bottom, training, segmentation on top (from no-images/<version>/time_<step>.txt).
# Above each bar is its speedup over the baseline of the same machine and panel (BASE-JAVA on one thread,
# BASE-JAVA-P on the run's threads); above the baseline, its total time.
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
          ('{threads} threads', [('java-p', 'BASE-JAVA-P'), ('tensor-cpp-omp', 'TENS-CPP'),
                                 ('tensor-cpp-blas-omp', 'TENS-CPP-BLAS')])]
STEPS = [('binarize', 'Binarization', '#7B1FA2'),      # purple 700, a darker shade of the paper's transbg
         ('learnmodel', 'Training', '#B2DFDB'),        # the paper's brickbg
         ('segmentation', 'Segmentation', '#2196F3')]  # blue 500, a darker shade of the paper's initbg
# short names of the machines, by the cpu name of machine.txt; any other machine shows its CPU model
MACHINES = {'ryzen_ai_9_hx_370': 'Ryzen AI 9 HX 370', 'xeon8460': 'Xeon 8460Y+'}
GRID = '#e7e7e7'

# layout, in points
WIDTH = 241.0                        # \columnwidth of the ACM two-column format
PLOT = 96.0                          # height of a panel
TOP = 22.0                           # room for the legend and the title of the first panel
TITLE = 14.0                         # room for the title of a panel below another
EDGE = 0.45                          # slots between the frame and the first and last bars of a panel
BAR = 0.72                           # bar width, in slots: one slot per bar, one empty slot between machines
MINSLOT = 9.0                        # narrowest slot for panels side by side, else one above the other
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
    # the short name, or the CPU model without the vendor, its marks and its number of cores
    if machine.get('cpu name') in MACHINES:
        return MACHINES[machine['cpu name']]
    szmodel = machine.get('cpu model', machine.get('cpu name', '?')).split(',')[0]
    szmodel = re.sub(r'\((R|TM)\)| CPU| Processor| \d+-Core| w/ .*| @ .*', '', szmodel)
    return re.sub(r'^(AMD|Intel) ', '', re.sub(r'\s+', ' ', szmodel).strip())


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


def drawPanel(fig, sztitle, versions, machines):
    # the bars of one panel, in slots (one per bar, an empty one between machines), their labels and the axes
    ax = fig.add_axes([0.1, 0.5, 0.3, 0.4])
    panel = {'ax': ax, 'groups': [], 'labels': [], 'slots': len(machines) * (len(versions) + 1) - 1 + 2 * EDGE}
    ticks, names = [], []
    for nmachine, m in enumerate(machines):
        dbase = sum(m['median'][versions[0][0]]) if versions[0][0] in m['median'] else None
        xs = []
        for nversion, (szversion, szname) in enumerate(versions):
            if szversion not in m['median']:
                continue
            x = EDGE + nmachine * (len(versions) + 1) + nversion + 0.5
            xs.append(x)
            ticks.append(x)
            names.append(szname)
            # the steps, then a black outline around the whole bar
            dtotal = 0.0
            for (_, _, szcolor), dtime in zip(STEPS, m['median'][szversion]):
                ax.bar(x, dtime, bottom=dtotal, width=BAR, color=szcolor, linewidth=0)
                dtotal += dtime
            ax.bar(x, dtotal, width=BAR, fill=False, edgecolor='black', linewidth=0.4)
            dlow, dhigh = m['spread'][szversion]
            if len(m['times'][szversion]) > 1:    # the spread of the runs
                ax.errorbar(x, dlow, yerr=[[0], [dhigh - dlow]], color='black', elinewidth=0.5, capsize=1.2,
                            capthick=0.5)
            # the speedup over the baseline of this machine, or the total time of the baseline
            bspeedup = nversion > 0 and dbase
            dabove = 1.5 if dhigh <= dtotal else 3.0    # points; farther from a whisker than from a bar
            text = ax.annotate('%.1f×' % (dbase / dtotal) if bspeedup else '%.0f s' % dtotal,
                               (x, max(dtotal, dhigh)), xytext=(0, dabove), textcoords='offset points', rotation=90,
                               ha='center', va='bottom', fontweight='bold' if bspeedup else 'normal')
            panel['labels'].append((max(dtotal, dhigh), dabove, text))
        if xs:
            panel['groups'].append((min(xs), max(xs), m))
    ax.set_xlim(0, panel['slots'])
    ax.set_xticks(ticks)
    ax.set_xticklabels(names, rotation=90)
    ax.tick_params(axis='x', pad=2)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_title(sztitle, loc='left', fontsize=FONT + 0.5, fontweight='bold', pad=3)
    ax.set_ylabel('Time (s)', labelpad=2)
    return panel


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
                         'xtick.color': 'black', 'ytick.color': 'black', 'xtick.major.size': 0,
                         'ytick.major.size': 2, 'ytick.major.width': 0.5, 'ytick.major.pad': 1.5,
                         'xtick.labelsize': FONT, 'ytick.labelsize': FONT})
    fig = plt.figure(figsize=(WIDTH / 72, 2), dpi=600)      # the size is set once the texts are measured
    renderer = fig.canvas.get_renderer()
    panels = [drawPanel(fig, sztitle.format(threads=szthreads), versions, machines) for sztitle, versions in PANELS]
    for npanel, panel in enumerate(panels):
        panel['threads'] = '{threads}' in PANELS[npanel][0]
    fig.canvas.draw()

    # the top of each time axis: every label above a bar ends at least 2 pt below the frame
    for panel in panels:
        panel['ax'].set_ylim(0, max(dy * PLOT / (PLOT - 2 - dabove - points(text, renderer, 1))
                                    for dy, dabove, text in panel['labels']))
    fig.canvas.draw()

    # the widths of the time axes and of the slots: side by side, the time title on the left only, if the slots are
    # wide enough, else one panel above the other, each with its title
    dtitle = points(panels[0]['ax'].yaxis.label, renderer, 0) + 2
    for panel in panels:
        panel['yaxis'] = max(points(t, renderer, 0) for t in panel['ax'].get_yticklabels() if t.get_text()) + 3.5
    dslot = (WIDTH - dtitle - sum(p['yaxis'] for p in panels) - 4 * (len(panels) - 1) - 1) / \
        sum(p['slots'] for p in panels)
    bcolumns = dslot >= MINSLOT
    for npanel, panel in enumerate(panels):
        if bcolumns:
            panel['slot'] = dslot
            if npanel > 0:
                panel['ax'].set_ylabel('')
        else:    # the frames aligned on the widest time axis
            panel['yaxis'] = max(p['yaxis'] for p in panels)
            panel['slot'] = (WIDTH - dtitle - panel['yaxis'] - 1) / panel['slots']

    # the machine names, wrapped the same in every panel to the narrowest group and the gap next to it; with
    # threads that differ, the panels on the run's threads add them
    for m in machines:
        dwidth = min(((dlast - dfirst + 1.6) * p['slot'] for p in panels for dfirst, dlast, n in p['groups']
                      if n is m), default=WIDTH)
        m['label'] = wrap(m['name'], dwidth, renderer, fig)
    for panel in panels:
        panel['names'] = max(points(t, renderer, 1) for t in panel['ax'].get_xticklabels())
        panel['machines'] = [m['label'] + ('\nN = %s' % m['threads'] if panel['threads'] and len(threads) > 1
                                           else '') for _, _, m in panel['groups']]
        nlines = max(sz.count('\n') + 1 for sz in panel['machines'])
        panel['bottom'] = 2 + panel['names'] + 3 + nlines * FONT * 1.2 + 2
    if bcolumns:    # one bottom band for the panels side by side
        for panel in panels:
            panel['names'] = max(p['names'] for p in panels)
            panel['bottom'] = max(p['bottom'] for p in panels)

    # the positions, in points from the top left corner
    dx, dy = dtitle, TOP
    for panel in panels:
        panel['x'], panel['y'] = dx + panel['yaxis'], dy
        if bcolumns:
            dx += panel['yaxis'] + panel['slot'] * panel['slots'] + 4
        else:
            dy += PLOT + panel['bottom'] + TITLE
    dheight = TOP + PLOT + panels[-1]['bottom'] if bcolumns else dy - TITLE
    fig.set_size_inches(WIDTH / 72, dheight / 72)
    for panel in panels:
        ax = panel['ax']
        ax.set_position([panel['x'] / WIDTH, (dheight - panel['y'] - PLOT) / dheight,
                         panel['slot'] * panel['slots'] / WIDTH, PLOT / dheight])
        for (dfirst, dlast, _), szlabel in zip(panel['groups'], panel['machines']):
            # a bracket under the version names of the group, and the machine under it
            dbracket = -(2 + panel['names'] + 2) / PLOT
            ax.plot([dfirst - BAR / 2, dlast + BAR / 2], [dbracket, dbracket], color='black', linewidth=0.5,
                    clip_on=False, transform=ax.get_xaxis_transform())
            ax.text((dfirst + dlast) / 2, dbracket - 1 / PLOT, szlabel, ha='center', va='top', linespacing=1.15,
                    transform=ax.get_xaxis_transform())

    # the legend, above the panels, from the left edge of the first one
    fig.legend(handles=[Patch(facecolor=c, edgecolor='black', linewidth=0.4, label=n) for _, n, c in STEPS],
               loc='upper left', bbox_to_anchor=(panels[0]['x'] / WIDTH, 1 - 1.5 / dheight), ncol=len(STEPS),
               frameon=False, handlelength=1.2, handleheight=0.9, handletextpad=0.4, columnspacing=1.5,
               borderaxespad=0, borderpad=0)
    fig.savefig(OUTPUT, dpi=600, facecolor='white')
    print('\nwrote %s (%.0f x %.0f pt, panels %s)' % (OUTPUT, WIDTH, dheight,
                                                       'side by side' if bcolumns else 'one above the other'))


if __name__ == '__main__':
    runs = sys.argv[1:]
    if not runs or not all(os.path.exists(os.path.join(r, 'machine.txt')) for r in runs):
        found = sorted(d for d in glob.glob(os.path.join('out', '*')) if os.path.exists(os.path.join(d, 'machine.txt')))
        raise SystemExit('usage: python3 plot_architectures.py <run folder> [<run folder> ...]\nthe runs in out/:\n  ' +
                         ('\n  '.join(found) if found else '(none yet)'))
    main(runs)
