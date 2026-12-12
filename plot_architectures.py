# plot_architectures.py - the end-to-end time of the paper's versions on several machines, as one figure across the
# two columns of the ACM format (506 pt wide, so the fonts keep their size when the figure is included with
# width=\textwidth). Give it the run folders of run_pipeline.sh
# (out/<name>_<input>_<date>_<time>/), one or more per machine:
#   python3 plot_architectures.py out/ryzen_ai_9_hx_370_1mark_2026-12-09_16-12-09 out/xeon8460_1mark_2026-12-11_10-58-58
# Saves out/architectures.png (600 dpi) and prints the times.
#
# Two panels (PANELS), side by side, or one above the other when the bars would not fit side by side: sequential
# chromosomes (BASE-JAVA, ChromHMM's default training, and the versions on one thread or on a GPU that follow it) and
# parallel chromosomes (BASE-JAVA-P, ChromHMM's -p, and the versions compared with it: the multi-threaded ones and
# TENS-GPU-P). In each panel one group of vertical bars per machine, in the order of the command line, under the
# machine's CPU and, on a second line, its GPU; one bar per version that ran there, the baseline first (the GPU
# versions only on a machine with a GPU). Each bar is split into the three steps of the pipeline, binarization at the
# bottom, training, segmentation on top (from no-images/<version>/time_<step>.txt). Above each bar is its speedup over
# the baseline of the same machine and panel; inside the training block of the baseline, its total time in seconds
# (above the bar if it does not fit).
# Runs of the same machine (same CPU, GPU and threads in machine.txt) are merged: every time is the median of the
# runs, and a whisker on the bar spans the fastest to the slowest total. A run on one thread (threads: 1 in
# machine.txt) has bars in the first panel only; given with runs on more threads of the same CPU and GPU, it gives
# the first panel of that machine, and they give the second.
#
# Colors and patterns are readable with color-vision deficiencies and in grayscale. Training, the large block, takes
# the paper's light purple (transbg) and no pattern. Binarization and segmentation are thin slivers, too thin for the
# paper's light colors, so they take a dark blue with white lines and a rose with white crossed lines. The three
# differ by at least 15 (OKLab distance x100) with normal vision and simulated protanopia, deuteranopia and
# tritanopia, and by 0.2 in lightness (0.84, 0.42, 0.64); the patterns tell them apart without color.

import glob
import os
import re
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

OUTPUT = os.path.join('out', 'architectures.png')
VARIANT = 'no-images'                # the paper's runs: training without ChromHMM's per-iteration images
# the panels: (title, runs on the run's threads or not, [(folder of run_pipeline.sh, name in the paper)]), the
# baseline of the speedups first
PANELS = [('Sequential chromosomes', False, [('java', 'BASE-JAVA'), ('tensor-java', 'TENS-JAVA'),
                                             ('tensor-cpp', 'TENS-CPP'), ('tensor-cpp-blas', 'TENS-BLAS'),
                                             ('tensor-cuda', 'TENS-GPU')]),
          ('Parallel chromosomes', True, [('java-p', 'BASE-JAVA-P'), ('tensor-cpp-omp', 'TENS-CPP-OMP'),
                                          ('tensor-cpp-blas-omp', 'TENS-BLAS-OMP'), ('tensor-cuda-p', 'TENS-GPU-P')])]
# the steps, bottom up: (file of the time, name, color, matplotlib hatch or '', color of the hatch lines)
STEPS = [('binarize', 'Binarization', '#0D47A1', '//////', 'white'),       # blue 900, a dark shade of initbg
         ('learnmodel', 'Training', '#E1BEE7', '', None),                   # the paper's transbg
         ('segmentation', 'Segmentation', '#EC407A', 'xxxxxx', 'white')]    # pink 400, a rose
# short names of the machines, by the cpu name of machine.txt (a name too long for its group breaks at its \n); any
# other machine shows its CPU model. A machine with a GPU adds the short name of its GPU, by the gpu name of
# machine.txt (or its GPU model)
MACHINES = {'ryzen_ai_9_hx_370': 'Ryzen AI 9\nHX 370', 'xeon8460': 'Xeon 8460Y+', 'xeon8460y': 'Xeon 8460Y+',
            'xeon8460y-excl': 'Xeon 8460Y+', 'xeon8460y-shared': 'Xeon 8460Y+', 'ryzen7-4800h': 'Ryzen 7 4800H',
            'epyc7452': 'EPYC 7452', 'm5': 'Apple M5'}
GPUS = {'h100': 'H100', 'rtx3060-laptop': 'RTX 3060'}
GRID = '#e7e7e7'

# layout, in points
WIDTH = 506.0                        # \textwidth of the ACM two-column format: the figure spans both columns
PLOT = 62.0                          # height of a panel
TOP = 10.0                           # room for the titles, and the legend on the line of the first one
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
    # the short name of the CPU, or its model without the vendor, its marks and its number of cores; then the short
    # name of the GPU, or its model without the vendor and "Laptop GPU", or None
    if machine.get('cpu name') in MACHINES:
        szcpu = MACHINES[machine['cpu name']]
    else:
        szmodel = machine.get('cpu model', machine.get('cpu name', '?')).split(',')[0]
        szmodel = re.sub(r'\((R|TM)\)| CPU| Processor| \d+-Core| w/ .*| with .*| @ .*', '', szmodel)
        szcpu = re.sub(r'^(AMD|Intel) ', '', re.sub(r'\s+', ' ', szmodel).strip())
    szgpu = machine.get('gpu name', '-')
    if szgpu == '-':
        return szcpu, None
    szmodel = re.sub(r'^NVIDIA (GeForce )?| Laptop GPU$| GPU$', '', machine.get('gpu model', szgpu))
    return szcpu, GPUS.get(szgpu, szmodel)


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
        szcpu, szgpu = machineName(machine)
        entry = machines.setdefault(key, {'name': (szcpu + (' + ' + szgpu if szgpu else '')).replace('\n', ' '),
                                          'label': szcpu + ('\n' + szgpu if szgpu else ''),   # under the bars
                                          'threads': machine.get('threads', '?'), 'times': {}})
        for _, bthreads, versions in PANELS:
            if bthreads and entry['threads'] == '1':
                continue    # a run on one thread has nothing for the panel on the run's threads
            for szversion, _ in versions:
                steps = [readTime(szrun, szversion, szstep) for szstep, _, _, _, _ in STEPS]
                if all(t is not None for t in steps):
                    entry['times'].setdefault(szversion, []).append(steps)
    # a machine with runs on one thread and on more threads: the first panel from the runs on one thread, the other
    # from the runs on more threads, as one machine in the place of the latter
    sequential = [szversion for _, bthreads, versions in PANELS if not bthreads for szversion, _ in versions]
    for key, entry in list(machines.items()):
        single = machines.get((key[0], key[1], '1'))
        if entry['threads'] != '1' and single:
            entry['times'] = {v: t for v, t in entry['times'].items() if v not in sequential}
            entry['times'].update((v, t) for v, t in single['times'].items() if v in sequential)
            del machines[(key[0], key[1], '1')]
    for entry in machines.values():
        entry['median'] = {v: [statistics.median(s) for s in zip(*runs)] for v, runs in entry['times'].items()}
        entry['spread'] = {v: (min(map(sum, runs)), max(map(sum, runs))) for v, runs in entry['times'].items()}
    return list(machines.values())


def printTimes(machines):
    # the times, for the text of the paper
    nwidth = max(len(m['name']) for m in machines) + 2
    for sztitle, _, versions in PANELS:
        print('\n%s\n%-*s%-15s%5s%10s%10s%10s%10s%9s' % (sztitle, nwidth, 'machine', 'version', 'runs', 'binarize',
                                                       'train', 'segment', 'total', 'speedup'))
        for m in machines:
            dbase = sum(m['median'][versions[0][0]]) if versions[0][0] in m['median'] else None
            for szversion, szname in versions:
                if szversion in m['median']:
                    steps = m['median'][szversion]
                    print('%-*s%-15s%5d%10.1f%10.1f%10.1f%10.1f%9s' % (
                        nwidth, m['name'], szname, len(m['times'][szversion]), *steps, sum(steps),
                        '%.1fx' % (dbase / sum(steps)) if dbase else '-'))
            if not dbase and any(szversion in m['median'] for szversion, _ in versions):
                print('warning: no %s on %s: no speedups there' % (versions[0][1], m['name']))


def points(artist, renderer, axis):
    # the size of a drawn text along an axis (0 = x, 1 = y), in points
    extent = artist.get_window_extent(renderer)
    return (extent.width if axis == 0 else extent.height) * 72 / artist.figure.dpi


def drawPanel(fig, sztitle, versions, machines):
    # the bars of one panel, in slots (one per bar that ran, an empty one between machines), their labels and the
    # axes; a version or a machine that did not run there (e.g. without a GPU) leaves no gap
    ax = fig.add_axes([0.1, 0.5, 0.3, 0.4])
    ran = [m for m in machines if any(szversion in m['median'] for szversion, _ in versions)]
    nbars = sum(1 for m in ran for szversion, _ in versions if szversion in m['median'])
    panel = {'ax': ax, 'groups': [], 'labels': [], 'bases': [], 'slots': nbars + len(ran) - 1 + 2 * EDGE}
    ticks, names = [], []
    dcursor = EDGE
    for m in ran:
        dbase = sum(m['median'][versions[0][0]]) if versions[0][0] in m['median'] else None
        xs = []
        for nversion, (szversion, szname) in enumerate(versions):
            if szversion not in m['median']:
                continue
            x = dcursor + 0.5
            dcursor += 1
            xs.append(x)
            ticks.append(x)
            names.append(szname)
            # the steps with their patterns (the lines of a pattern take the color of its edge, which is not drawn),
            # a thin line between two steps, then a black outline around the whole bar
            dtotal = 0.0
            for (_, _, szcolor, szhatch, szlines), dtime in zip(STEPS, m['median'][szversion]):
                ax.bar(x, dtime, bottom=dtotal, width=BAR, color=szcolor, linewidth=0)
                if szhatch:
                    ax.bar(x, dtime, bottom=dtotal, width=BAR, facecolor='none', edgecolor=szlines, linewidth=0,
                           hatch=szhatch)
                if dtotal > 0:
                    ax.hlines(dtotal, x - BAR / 2, x + BAR / 2, color='black', linewidth=0.3)
                dtotal += dtime
            ax.bar(x, dtotal, width=BAR, fill=False, edgecolor='black', linewidth=0.4)
            dlow, dhigh = m['spread'][szversion]
            bwhisker = len(m['times'][szversion]) > 1
            if bwhisker:    # the spread of the runs
                ax.errorbar(x, dlow, yerr=[[0], [dhigh - dlow]], color='black', elinewidth=0.5, capsize=1.2,
                            capthick=0.5)
            # above the bar its speedup over the baseline of this machine; the total time of the baseline, in seconds,
            # inside its training block instead (main() moves it above the bar if it does not fit there)
            dend = max(dtotal, dhigh) if bwhisker else dtotal
            dabove = 3.0 if bwhisker and dhigh > dtotal else 1.5    # points; farther from a whisker than a bar
            if nversion > 0 and dbase:
                text = ax.annotate('%.1f×' % (dbase / dtotal), (x, dend), xytext=(0, dabove),
                                   textcoords='offset points', rotation=90, ha='center', va='bottom',
                                   fontweight='bold')
                panel['labels'].append((dend, dabove, text))
            else:
                dbin, dtrain, _ = m['median'][szversion]
                text = ax.annotate('%.0f' % dtotal, (x, dbin + dtrain), xytext=(0, -1.5),
                                   textcoords='offset points', rotation=90, ha='center', va='top')
                panel['bases'].append({'text': text, 'x': x, 'end': dend, 'above': dabove, 'train': dtrain})
        panel['groups'].append((min(xs), max(xs), m))
        dcursor += 1                                  # the empty slot before the next machine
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


def main(runs):
    machines = readMachines(runs)
    printTimes(machines)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FONT, 'text.color': 'black',
                         'axes.edgecolor': 'black', 'axes.linewidth': 0.5, 'axes.labelcolor': 'black',
                         'xtick.color': 'black', 'ytick.color': 'black', 'xtick.major.size': 0,
                         'ytick.major.size': 2, 'ytick.major.width': 0.5, 'ytick.major.pad': 1.5,
                         'xtick.labelsize': FONT, 'ytick.labelsize': FONT, 'hatch.linewidth': 0.4})
    fig = plt.figure(figsize=(WIDTH / 72, 2), dpi=600)      # the size is set once the texts are measured
    renderer = fig.canvas.get_renderer()
    panels = [drawPanel(fig, sztitle, versions, machines) for sztitle, _, versions in PANELS]
    fig.canvas.draw()

    # the top of each time axis: every bar and every label above a bar end at least 2 pt below the frame. The time of
    # a baseline stays in its training block if it fits there with 1 pt to spare, else it goes above the bar, which
    # can lower the bars of the panel and push other times out: repeat until none moves
    for panel in panels:
        while True:
            dtop = max([dy * PLOT / (PLOT - 2 - dabove - points(text, renderer, 1))
                        for dy, dabove, text in panel['labels']] +
                       [base['end'] * PLOT / (PLOT - 2) for base in panel['bases']])
            out = [base for base in panel['bases'] if base['train'] * PLOT / dtop < points(base['text'], renderer, 1)
                   + 2.5]
            if not out:
                break
            for base in out:
                base['text'].xy = (base['x'], base['end'])
                base['text'].xyann = (0, base['above'])
                base['text'].set_verticalalignment('bottom')
                panel['labels'].append((base['end'], base['above'], base['text']))
                panel['bases'].remove(base)
        panel['ax'].set_ylim(0, dtop)
    fig.canvas.draw()

    # the widths of the time axes and of the slots: side by side, the time title on the left only, if the slots are
    # wide enough, else one panel above the other, each with its title
    dtitle = 0.5 + points(panels[0]['ax'].yaxis.label, renderer, 0) + 2    # with a margin of 0.5 pt on the left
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

    # the machine names, the CPU and, on a second line, the GPU
    for panel in panels:
        panel['names'] = max(points(t, renderer, 1) for t in panel['ax'].get_xticklabels())
        panel['machines'] = [m['label'] for _, _, m in panel['groups']]
        nlines = max(sz.count('\n') + 1 for sz in panel['machines'])
        panel['bottom'] = 2 + panel['names'] + 3 + nlines * FONT * 1.2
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

    # the legend, on the line of the first title, up to the right edge of the first panel: each step as a square of
    # its color and its pattern, with a black outline
    handles = [tuple([Patch(facecolor=szcolor, linewidth=0)] +
                     ([Patch(facecolor='none', edgecolor=szlines, linewidth=0, hatch=szhatch)] if szhatch else []) +
                     [Patch(facecolor='none', edgecolor='black', linewidth=0.4)])
               for _, _, szcolor, szhatch, szlines in STEPS]
    fig.legend(handles, [szname for _, szname, _, _, _ in STEPS], handler_map={tuple: HandlerTuple(ndivide=1)},
               loc='lower right', bbox_to_anchor=((panels[0]['x'] + panels[0]['slot'] * panels[0]['slots']) / WIDTH,
                                                  (dheight - panels[0]['y'] + 2.5) / dheight),
               ncol=len(STEPS), frameon=False, handlelength=1.6, handleheight=1.1, handletextpad=0.4,
               columnspacing=1.5, borderaxespad=0, borderpad=0)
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
