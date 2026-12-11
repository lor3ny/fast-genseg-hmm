# summarize_likwid.py - the table of a LIKWID profile made by profile_likwid.sh
# (out/likwid_<cpu name>_<input>_<date>_<time>/):
# for every step of every version, the time, the instructions per cycle, the double-precision FLOPs and the share of
# them done by packed (vectorised) instructions, the bytes moved to and from main memory, and the energy.
#   python3 summarize_likwid.py out/likwid_ryzen_ai_9_hx_370_1mark_<date>_<time>
# Prints the table and saves it as summary.csv in the profile's folder.
#
# Every number comes from the raw counts of likwid-perfctr, summed over all the hardware threads of the machine, and
# not from LIKWID's metrics, so that a correction (BYTES_PER_CAS) needs no new run. Event names of AMD Zen 5:
#   FLOPS_DP  RETIRED_INSTRUCTIONS and CPU_CLOCKS_UNHALTED (IPC = their ratio over all the busy hardware threads),
#             RETIRED_SSE_AVX_FLOPS_ALL_DP_SCALAR and _PACKED (FLOPs, not instructions)
#   MEM       CAS_CMD_RD and CAS_CMD_WR of every memory controller, one access = BYTES_PER_CAS bytes
#   ENERGY    RAPL_PKG_ENERGY (the whole chip), in joules; not RAPL_CORE_ENERGY, whose sum over the cores exceeds the
#             package's on the laptop's Ryzen AI 9 HX 370
# Each group is a separate run of the step. The time of a step is that of its FLOPS_DP run; a rate uses the time of
# its own run. Binarization is profiled once (the same ChromHMM code in every version) and counts in every total.

import csv
import glob
import math
import os
import sys

# the versions of profile_likwid.sh: (folder, name in the paper, threads: 1 or the profile's), the baseline first
PANELS = [[('java', 'BASE-JAVA', 1), ('tensor-java', 'TENS-JAVA', 1), ('tensor-cpp', 'TENS-CPP', 1),
           ('tensor-cpp-blas', 'TENS-CPP-BLAS', 1)],
          [('java-p', 'BASE-JAVA-P', 0), ('tensor-cpp-omp', 'TENS-CPP', 0), ('tensor-cpp-blas-omp', 'TENS-CPP-BLAS', 0)]]
STEPS = [('learnmodel', 'Training'), ('segmentation', 'Segmentation')]
BINARIZE = ('java', 'binarize', 'Binarization')    # profiled once, with the command of java
BYTES_PER_CAS = 64.0                               # bytes moved by one memory access (CAS command)


def readMachine(szrun):
    # the first block of the profile's machine.txt ("key:  value" lines, up to the first empty line), as a dict
    machine = {}
    with open(os.path.join(szrun, 'machine.txt')) as f:
        for szline in f:
            if not szline.strip():
                break
            szkey, _, szvalue = szline.partition(':')
            machine[szkey.strip()] = szvalue.strip()
    return machine


def number(szvalue):
    # a value of a LIKWID CSV as a float; nan for an empty field, '-' or 'nan'
    try:
        return float(szvalue)
    except ValueError:
        return math.nan


def readCsv(szfile):
    # the counts of one CSV of likwid-perfctr -o (wrapper mode, one group): the "Sum" over the hardware threads of
    # every event (an event on several counters, as CAS_CMD_RD on every memory controller, is added up) and the
    # runtime; None if the step did not run
    if not os.path.isfile(szfile):
        return None
    events = {}
    druntime = math.nan
    sztable = ''
    with open(szfile) as f:
        for fields in csv.reader(f):
            if not fields:
                continue
            if fields[0] in ('TABLE', 'STRUCT'):
                sztable = fields[1]
            elif sztable.endswith('Raw STAT') and fields[0] != 'Event':
                szevent = fields[0][:-len(' STAT')] if fields[0].endswith(' STAT') else fields[0]
                events[szevent] = events.get(szevent, 0.0) + number(fields[2])
            elif sztable.endswith('Metric') and fields[0] == 'Runtime (RDTSC) [s]':
                druntime = number(fields[1])
    return {'events': events, 'time': druntime}


def readStep(szrun, szversion, szstep):
    # the numbers of one step of one version, from its three CSVs (FLOPS_DP, MEM, ENERGY); nan where a group is missing
    flops = readCsv(os.path.join(szrun, szversion, '%s_FLOPS_DP.csv' % szstep))
    mem = readCsv(os.path.join(szrun, szversion, '%s_MEM.csv' % szstep))
    energy = readCsv(os.path.join(szrun, szversion, '%s_ENERGY.csv' % szstep))
    if flops is None and mem is None and energy is None:
        return None
    step = {}
    step['time'] = flops['time'] if flops else math.nan
    fe = flops['events'] if flops else {}
    step['instructions'] = fe.get('RETIRED_INSTRUCTIONS', math.nan)
    step['cycles'] = fe.get('CPU_CLOCKS_UNHALTED', math.nan)
    step['flops_scalar'] = fe.get('RETIRED_SSE_AVX_FLOPS_ALL_DP_SCALAR', math.nan)
    step['flops_packed'] = fe.get('RETIRED_SSE_AVX_FLOPS_ALL_DP_PACKED', math.nan)
    step['flops'] = step['flops_scalar'] + step['flops_packed']
    step['ipc'] = step['instructions'] / step['cycles'] if step['cycles'] else math.nan
    step['gflops'] = step['flops'] / step['time'] / 1e9
    step['vector'] = 100.0 * step['flops_packed'] / step['flops'] if step['flops'] else math.nan
    me = mem['events'] if mem else {}
    step['time_mem'] = mem['time'] if mem else math.nan
    step['bytes'] = (me.get('CAS_CMD_RD', math.nan) + me.get('CAS_CMD_WR', math.nan)) * BYTES_PER_CAS
    step['bytes_read'] = me.get('CAS_CMD_RD', math.nan) * BYTES_PER_CAS
    step['gbs'] = step['bytes'] / step['time_mem'] / 1e9
    ee = energy['events'] if energy else {}
    step['time_energy'] = energy['time'] if energy else math.nan
    step['energy_pkg'] = ee.get('RAPL_PKG_ENERGY', math.nan)
    step['power_pkg'] = step['energy_pkg'] / step['time_energy']
    return step


def cell(dvalue, szformat):
    return '-' if dvalue is None or math.isnan(dvalue) else szformat % dvalue


COLUMNS = [('Time s', 'time', '%.1f'), ('Instr 1e9', 'instructions', '%.0f', 1e-9), ('IPC', 'ipc', '%.2f'),
           ('GFLOP', 'flops', '%.1f', 1e-9), ('GFLOP/s', 'gflops', '%.2f'), ('Vector %', 'vector', '%.0f'),
           ('Mem GB', 'bytes', '%.1f', 1e-9), ('Mem GB/s', 'gbs', '%.2f'), ('Pkg J', 'energy_pkg', '%.0f'),
           ('Pkg W', 'power_pkg', '%.1f')]


def printTable(sztitle, rows):
    # rows: (name, step dict); one line per row, the columns of COLUMNS
    print(sztitle)
    nname = max(len(szname) for szname, _ in rows)
    print('  ' + ' ' * nname + ''.join('%11s' % column[0] for column in COLUMNS))
    for szname, step in rows:
        cells = []
        for column in COLUMNS:
            dvalue = step[column[1]] * (column[3] if len(column) > 3 else 1.0)
            cells.append('%11s' % cell(dvalue, column[2]))
        print('  ' + szname.ljust(nname) + ''.join(cells))
    print()


def main(szrun):
    machine = readMachine(szrun)
    szthreads = machine.get('threads', '?')
    print('Profile %s: %s, %s threads, input %s, chromosomes %s, %s' % (
        szrun, machine.get('cpu model', '?'), szthreads, machine.get('input', '?'), machine.get('chromosomes', '?'),
        machine.get('likwid', '?')))
    print('Memory bytes = memory accesses x %.0f; counts summed over all hardware threads.\n' % BYTES_PER_CAS)
    binarize = readStep(szrun, BINARIZE[0], BINARIZE[1])
    if binarize:
        printTable('%s (the same in every version)' % BINARIZE[2], [('ChromHMM BinarizeBam', binarize)])
    records = []
    if binarize:
        records.append(('-', 'ChromHMM BinarizeBam', '1', 'binarize', binarize))
    for panel in PANELS:
        for szstep, szsteplabel in STEPS:
            rows = []
            for szversion, szname, nthreads in panel:
                step = readStep(szrun, szversion, szstep)
                if step is None:
                    continue
                szshown = '%s (%s)' % (szname, nthreads or szthreads)
                rows.append((szshown, step))
                records.append((szversion, szname, str(nthreads or szthreads), szstep, step))
            if rows:
                printTable('%s, %s thread%s' % (szsteplabel, panel[0][2] or szthreads,
                                                '' if panel[0][2] == 1 else 's'), rows)
    # end to end: binarization + training + segmentation, the energy and time ratios over the panel's baseline
    print('End to end (binarization + training + segmentation)')
    print('  %-22s%11s%11s%13s%13s' % ('', 'Time s', 'Pkg J', 'Time ratio', 'Energy ratio'))
    for panel in PANELS:
        base = None
        for szversion, szname, nthreads in panel:
            steps = [readStep(szrun, szversion, szstep) for szstep, _ in STEPS]
            if None in steps or binarize is None:
                continue
            dtime = binarize['time'] + sum(step['time'] for step in steps)
            denergy = binarize['energy_pkg'] + sum(step['energy_pkg'] for step in steps)
            if base is None:
                base = (dtime, denergy)
            print('  %-22s%11s%11s%13s%13s' % ('%s (%s)' % (szname, nthreads or szthreads), cell(dtime, '%.1f'),
                                              cell(denergy, '%.0f'), cell(base[0] / dtime, '%.1fx'),
                                              cell(base[1] / denergy, '%.1fx')))
    # summary.csv: one row per version and step, every number
    szcsv = os.path.join(szrun, 'summary.csv')
    keys = ['time', 'instructions', 'cycles', 'ipc', 'flops_scalar', 'flops_packed', 'flops', 'gflops', 'vector',
            'time_mem', 'bytes_read', 'bytes', 'gbs', 'time_energy', 'energy_pkg', 'power_pkg']
    with open(szcsv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['version', 'name', 'threads', 'step'] + keys)
        for szversion, szname, szthr, szstep, step in records:
            writer.writerow([szversion, szname, szthr, szstep] + ['%.6g' % step[key] for key in keys])
    print('\nwrote %s' % szcsv)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('usage: python3 summarize_likwid.py <profile folder>   (a folder written by profile_likwid.sh)')
        for szrun in sorted(glob.glob(os.path.join('out', 'likwid_*'))):
            print('  ' + szrun)
        sys.exit(1)
    main(sys.argv[1])
