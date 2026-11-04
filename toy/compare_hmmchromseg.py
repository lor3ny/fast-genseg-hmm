"""Run HMMChromSeg and the EpiSegMix toy on the same input, and compare their results and execution.

    python compare_hmmchromseg.py                            # synthetic Gaussian data, a few seconds
    python compare_hmmchromseg.py --data k562                # the K562 pilot regions, about 16 minutes
    python compare_hmmchromseg.py --data k562 --max-iter 20  # the same, stopped after 20 iterations

Both programs get the same files and the same command line (-t -m -c -r -i -e -p -o -v -d):
HMMChromSeg from baseline/episegmix/HMM/build, and the toy through hmmchromseg_toy.py. Every
mark is a Gaussian ("GA"), the one emission family the toy implements. The toy always runs in
one thread; HMMChromSeg runs with -p (default 1), and even then runs backward on a second thread.

Inputs (--data):
  synthetic  counts simulated from a Gaussian HMM with sticky transitions, split into equal
             regions. The starting model moves the true means and standard deviations by up to
             20% and leaves pi and A out, so both programs start them uniform.
  k562       baseline/episegmix/run/train.txt and regions.txt, the pilot regions of the profiled
             run (one region). The starting model comes from EpiSegMix's own src/init_HMM.py
             (k-means) with every mark set to GA. That script needs pandas, scikit-learn and
             PyYAML, so it runs with --init-python.

Results compared: iterations and stop reason, the log-likelihood every 10 iterations and at the
end, AIC and BIC, the trained pi, A, means and standard deviations, the Viterbi path, the
posterior decoding, and the states reported with zero membership. Execution: wall time, CPU
time and peak memory of each program, and the toy's own breakdown by phase.

The report is printed and saved as report.json in the output directory. The exit status is 1
if a result differs by more than its tolerance, and 2 if a program failed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from hmmchromseg_toy import GaussianHMMParams, simulate

TOY_DIR = Path(__file__).resolve().parent
EPISEGMIX = TOY_DIR.parent / "baseline" / "episegmix"
K562_MARKS = ["H3K27me3", "H3K9me3", "H3K36me3", "H3K4me3", "H3K4me1", "H3K27ac"]
CONDA_PYTHON = Path("/envs/episegmix/bin/python")    # the episegmix conda env, which has init_HMM.py's packages

# HMMChromSeg prints log-likelihoods, AIC, BIC and posteriors with 6 significant digits. The model
# files keep 17, so the trained parameters are compared close to float64 precision.
TOL_PRINTED = 1e-5      # relative, for one value printed with 6 significant digits (rounding error <= 5e-6)
TOL_POSTERIOR = 1e-6    # absolute, for posteriors printed by both programs: two equal values can round to
                        # neighbouring last digits, 1e-6 apart for posteriors in [0.1, 1]
TOL_PARAMS = 1e-8       # absolute for pi and A, relative for means and standard deviations


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def prepare_synthetic(inp: Path, args) -> tuple[Path, Path, Path, str]:
    rng = np.random.default_rng(args.seed)
    N, M, T, R = args.states, args.marks, args.bins, args.regions
    A = np.full((N, N), 0.02 / (N - 1))
    np.fill_diagonal(A, 0.98)
    truth = GaussianHMMParams(np.full(N, 1 / N), A, rng.uniform(0, 30, (N, M)), rng.uniform(1, 5, (N, M)))
    starts = [int(s) for s in np.linspace(0, T, R, endpoint=False)]
    _, X = simulate(truth, starts, T, rng)
    mu = truth.mu * rng.uniform(0.8, 1.2, (N, M))
    sd = truth.sigma * rng.uniform(0.8, 1.2, (N, M))
    model = {"states": N, "marker": [f"mark{k + 1}" for k in range(M)], "coverage_marker": [],
             "emission": [[{"distribution": "GA", "parameters": {"mean": mu[i, k], "std": sd[i, k]}}
                           for k in range(M)] for i in range(N)]}
    init, counts, regions = inp / "init.json", inp / "counts.txt", inp / "regions.txt"
    init.write_text(json.dumps(model, indent=4) + "\n")
    np.savetxt(counts, X, fmt="%d", delimiter="\t")
    regions.write_text("\n".join(map(str, starts)) + "\n")
    return init, counts, regions, f"synthetic: {T} bins in {R} regions, {N} states, {M} marks, seed {args.seed}"


def prepare_k562(inp: Path, args) -> tuple[Path, Path, Path, str]:
    counts, regions = EPISEGMIX / "run" / "train.txt", EPISEGMIX / "run" / "regions.txt"
    spec, init = inp / "ga_model.yaml", inp / "init.json"
    spec.write_text("states: 8\nmarker: 6\nmarker_spec:\n"
                    + "".join(f"  - {{name: {m}, distribution: GA}}\n" for m in K562_MARKS))
    r = subprocess.run([str(args.init_python), str(EPISEGMIX / "src" / "init_HMM.py"),
                        "-d", str(counts), "-m", str(spec), "-j", str(init)], capture_output=True, text=True)
    if r.returncode != 0 or not init.exists():
        sys.exit(f"init_HMM.py failed with {args.init_python} (it needs pandas, scikit-learn and PyYAML):\n{r.stderr}")
    with open(counts) as f:
        T = sum(1 for _ in f)
    with open(regions) as f:
        R = len(f.read().split())
    return init, counts, regions, f"k562: pilot regions, {T} bins in {R} region(s), 8 states, 6 marks, init_HMM.py start"


# ---------------------------------------------------------------------------
# Running and parsing
# ---------------------------------------------------------------------------

def run(cmd: list, out: Path, name: str) -> dict:
    """Run one program with its output in files. Wall time is measured here; CPU time and peak
    memory come from wait4, so they cover every thread of that process and nothing else."""
    cmd = [str(c) for c in cmd]
    with open(out / f"{name}.stdout", "w") as so, open(out / f"{name}.stderr", "w") as se:
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=so, stderr=se, cwd=out)
        _, status, usage = os.wait4(proc.pid, 0)
        wall = time.perf_counter() - t0
    proc.returncode = os.waitstatus_to_exitcode(status)
    return {"cmd": cmd, "returncode": proc.returncode, "wall": wall, "user": usage.ru_utime,
            "sys": usage.ru_stime, "max_rss_mb": usage.ru_maxrss / 1024,
            "stdout": (out / f"{name}.stdout").read_text(), "stderr": (out / f"{name}.stderr").read_text()}


def parse_training(stdout: str, stderr: str, max_iter: int) -> dict:
    """What HMM::train printed (the toy prints the same lines)."""
    done = re.search(r"Training successfully completed after (\d+) iterations with loglikelihood (\S+)", stdout)
    n, ll = int(done[1]), float(done[2])
    if "Training stopped: new likelihood smaller than old likelihood." in stdout:
        reason = "decreased"
    elif max_iter > 0 and n == max_iter:
        reason = "max_iter"
    else:
        reason = "nan" if np.isnan(ll) else "converged"
    return {"iterations": n, "stop_reason": reason, "log_likelihood": ll,
            "progress": {int(k): float(v) for k, v in
                         re.findall(r"Performed iteration (\d+) with loglikelihood (\S+)", stdout)},
            "aic": float(re.search(r"AIC: (\S+)", stdout)[1]),
            "bic": float(re.search(r"BIC: (\S+)", stdout)[1]),
            "zero_states": sorted({int(s) for s in re.findall(r"Membership coefficient are zero for state (\d+)", stderr)})}


def read_model(path: Path) -> dict[str, np.ndarray]:
    """The parameters of a model file, exactly as written (no renormalisation)."""
    m = json.loads(path.read_text())
    return {"pi": np.array([float(v) for v in m["initial_state_distribution"]]),
            "A": np.array([[float(v) for v in row] for row in m["transition_matrix"]]),
            "means": np.array([[float(c["parameters"]["mean"]) for c in row] for row in m["emission"]]),
            "standard deviations": np.array([[float(c["parameters"]["std"]) for c in row] for row in m["emission"]])}


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def rel_diff(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = np.maximum(np.maximum(np.abs(a), np.abs(b)), np.finfo(float).tiny)
    return float(np.max(np.abs(a - b) / scale)) if a.size else 0.0


def compare_results(out: Path, cpp: dict, toy: dict, timing: dict) -> list[dict]:
    rows = []

    def add(what, c, t, diff, tol, ok, fmt="{:g}"):
        rows.append({"what": what, "hmmchromseg": c, "toy": t,
                     "difference": diff if isinstance(diff, str) else fmt.format(diff),
                     "tolerance": tol, "ok": bool(ok)})

    add("iterations", cpp["iterations"], toy["iterations"], cpp["iterations"] - toy["iterations"], "0",
        cpp["iterations"] == toy["iterations"], "{:d}")
    add("stop reason", cpp["stop_reason"], toy["stop_reason"], "", "same", cpp["stop_reason"] == toy["stop_reason"])

    toy_ll = timing["log_likelihoods"]                  # full precision; the toy's stdout has 6 digits like HMMChromSeg's
    common = [k for k in cpp["progress"] if k <= len(toy_ll)]
    if common:
        d = rel_diff([cpp["progress"][k] for k in common], [toy_ll[k - 1] for k in common])
        add(f"log L every 10 iterations ({len(common)} values)", "", "", d, f"rel {TOL_PRINTED:g}",
            d <= TOL_PRINTED, "max rel {:.1e}")
    else:
        add("log L every 10 iterations", "", "", "none printed", "", True)
    for what, c, t in (("final log L", cpp["log_likelihood"], toy_ll[-1]),
                       ("AIC", cpp["aic"], timing["aic"]), ("BIC", cpp["bic"], timing["bic"])):
        d = rel_diff(c, t)
        add(what, f"{c:g}", f"{t:.10g}", d, f"rel {TOL_PRINTED:g}", d <= TOL_PRINTED, "max rel {:.1e}")

    m_cpp, m_toy = read_model(out / "hmmchromseg" / "final_model.json"), read_model(out / "toy" / "final_model.json")
    for name in ("pi", "A"):
        d = float(np.max(np.abs(m_cpp[name] - m_toy[name])))
        add(name, "", "", d, f"abs {TOL_PARAMS:g}", d <= TOL_PARAMS, "max abs {:.1e}")
    for name in ("means", "standard deviations"):
        d = rel_diff(m_cpp[name], m_toy[name])
        add(name, "", "", d, f"rel {TOL_PARAMS:g}", d <= TOL_PARAMS, "max rel {:.1e}")

    v_cpp = np.loadtxt(out / "hmmchromseg" / "viterbi.txt", dtype=int)
    v_toy = np.loadtxt(out / "toy" / "viterbi.txt", dtype=int)
    n = int(np.sum(v_cpp != v_toy))
    add("Viterbi path", "", "", f"{n} of {len(v_cpp)} bins differ", "0 bins", n == 0)
    p_cpp = np.loadtxt(out / "hmmchromseg" / "posterior.txt", ndmin=2)
    p_toy = np.loadtxt(out / "toy" / "posterior.txt", ndmin=2)
    same = p_cpp[:, 0] == p_toy[:, 0]
    add("posterior decoding, states", "", "", f"{int(np.sum(~same))} of {len(same)} bins differ", "0 bins", same.all())
    d = float(np.max(np.abs(p_cpp[same, 1] - p_toy[same, 1]))) if same.any() else 0.0
    add("posterior decoding, probabilities", "", "", d, f"abs {TOL_POSTERIOR:g}",
        d <= TOL_POSTERIOR * (1 + 1e-9), "max abs {:.1e}")      # 1 - 0.999999 is a hair above 1e-6 in floating point
    add("states with zero membership", cpp["zero_states"] or "none", toy["zero_states"] or "none", "", "same",
        cpp["zero_states"] == toy["zero_states"])
    return rows


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_table(header: list[str], rows: list[list], widths: list[int]) -> None:
    print("  " + "".join(f"{h:<{w}}" for h, w in zip(header, widths)).rstrip())
    for row in rows:
        print("  " + "".join(f"{str(c):<{w}}" for c, w in zip(row, widths)).rstrip())


def print_report(desc: str, args_line: str, rows: list[dict], cpp: dict, toy: dict, n_cpp: int, n_toy: int,
                 timing: dict, out: Path) -> None:
    print(f"\nInput: {desc}")
    print(f"Arguments for both programs: {args_line}")
    print(f"Files: {out}")

    print("\nResults")
    print_table(["", "HMMChromSeg", "toy", "difference", "tolerance", ""],
                [[r["what"], r["hmmchromseg"], r["toy"], r["difference"], r["tolerance"], "ok" if r["ok"] else "DIFFERENT"]
                 for r in rows], [36, 16, 16, 28, 14, 9])

    def cpu(r):
        return r["user"] + r["sys"]

    print("\nExecution (whole program: start-up, reading, training, decoding, writing)")
    print_table(["", "HMMChromSeg", "toy", "toy / HMMChromSeg"], [
        ["wall time", f"{cpp['wall']:.2f} s", f"{toy['wall']:.2f} s", f"{toy['wall'] / cpp['wall']:.1f}x"],
        ["CPU time (user + sys)", f"{cpu(cpp):.2f} s", f"{cpu(toy):.2f} s", f"{cpu(toy) / cpu(cpp):.1f}x"],
        ["CPU / wall", f"{cpu(cpp) / cpp['wall']:.2f}", f"{cpu(toy) / toy['wall']:.2f}", ""],
        ["peak memory", f"{cpp['max_rss_mb']:.0f} MB", f"{toy['max_rss_mb']:.0f} MB", ""],
        ["wall time / iteration", f"{cpp['wall'] / n_cpp:.3f} s", f"{toy['wall'] / n_toy:.3f} s",
         f"{(toy['wall'] / n_toy) / (cpp['wall'] / n_cpp):.1f}x"],
    ], [36, 16, 16, 18])

    n = timing["n_iterations"]
    train, e, m = timing["train_seconds"], timing["e_step_seconds"], timing["m_step_seconds"]
    phases = timing["e_phase_seconds"]
    parts = [("read inputs", timing["read_seconds"]), ("training", train),
             ("  E-step", e), *((f"    {p}", s) for p, s in phases.items()),
             ("    other", e - sum(phases.values())), ("  M-step", m), ("  other", train - e - m),
             ("write model", timing.get("write_model_seconds", 0.0)), ("Viterbi", timing.get("viterbi_seconds", 0.0)),
             ("posterior decoding", timing.get("posterior_seconds", 0.0))]
    top = sum(s for name, s in parts if not name.startswith(" "))
    parts.append(("Python start-up and the rest", toy["wall"] - top))
    print(f"\nToy breakdown ({n} iterations, from hmmchromseg_toy.py --timing)")
    print_table(["", "total", "share of wall", "per iteration"],
                [[name, f"{s:.3f} s", f"{100 * s / toy['wall']:.1f}%",
                  f"{s / n:.4f} s" if name.startswith(" ") else ""] for name, s in parts], [36, 12, 15, 14])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", choices=["synthetic", "k562"], default="synthetic", help="input data, see above")
    parser.add_argument("--bins", type=int, default=20_000, help="synthetic: number of bins")
    parser.add_argument("--states", type=int, default=5, help="synthetic: number of states")
    parser.add_argument("--marks", type=int, default=4, help="synthetic: number of marks")
    parser.add_argument("--regions", type=int, default=4, help="synthetic: number of regions")
    parser.add_argument("--seed", type=int, default=0, help="synthetic: random seed")
    parser.add_argument("--init-python", type=Path, default=CONDA_PYTHON if CONDA_PYTHON.exists() else Path(sys.executable),
                        help="k562: Python with pandas, scikit-learn and PyYAML, to run init_HMM.py")
    parser.add_argument("--max-iter", type=int, default=300, help="-i for both programs (HMMChromSeg's default)")
    parser.add_argument("--eps", type=float, default=0.1, help="-e for both programs (HMMChromSeg's default)")
    parser.add_argument("--threads", type=int, default=1, help="-p for HMMChromSeg; the toy ignores it")
    parser.add_argument("--hmmchromseg", type=Path, default=EPISEGMIX / "HMM" / "build" / "HMMChromSeg",
                        help="HMMChromSeg binary")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: a new temporary one)")
    args = parser.parse_args()

    out = args.out or Path(tempfile.mkdtemp(prefix="compare_hmmchromseg_"))
    for sub in ("input", "hmmchromseg", "toy"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    prepare = prepare_synthetic if args.data == "synthetic" else prepare_k562
    init, counts, regions, desc = prepare(out / "input", args)

    shared = ["-t", "-m", init, "-c", counts, "-r", regions, "-i", args.max_iter, "-e", args.eps, "-p", args.threads]
    results = {}
    for name, program in (("hmmchromseg", [args.hmmchromseg]),
                          ("toy", [sys.executable, TOY_DIR / "hmmchromseg_toy.py"])):
        d = out / name
        extra = ["--timing", d / "timing.json"] if name == "toy" else []
        print(f"Running {name} ...", flush=True)
        r = run(program + shared + ["-o", d / "final_model.json", "-v", d / "viterbi.txt", "-d", d / "posterior.txt"]
                + extra, d, "run")
        if r["returncode"] != 0:
            print(f"{name} failed with exit code {r['returncode']}:\n{r['stderr'][-2000:]}", file=sys.stderr)
            return 2
        print(f"  done in {r['wall']:.1f} s", flush=True)
        results[name] = r

    cpp_run, toy_run = results["hmmchromseg"], results["toy"]
    cpp = parse_training(cpp_run["stdout"], cpp_run["stderr"], args.max_iter)
    toy = parse_training(toy_run["stdout"], toy_run["stderr"], args.max_iter)
    timing = json.loads((out / "toy" / "timing.json").read_text())
    rows = compare_results(out, cpp, toy, timing)
    args_line = " ".join(str(a) for a in ["-t", "-i", args.max_iter, "-e", args.eps, "-p", args.threads])
    print_report(desc, args_line, rows, cpp_run, toy_run, cpp["iterations"], toy["iterations"], timing, out)

    report = {"input": desc, "arguments": args_line, "results": rows,
              "execution": {name: {k: v for k, v in r.items() if k not in ("stdout", "stderr")}
                            for name, r in results.items()},
              "hmmchromseg_training": cpp, "toy_training": toy, "toy_timing": timing}
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    ok = all(r["ok"] for r in rows)
    print(f"\n{'All results match' if ok else 'Some results differ'}. Report: {out / 'report.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
