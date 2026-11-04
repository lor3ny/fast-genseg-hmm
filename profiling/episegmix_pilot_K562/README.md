# HMMChromSeg profile: K562 pilot-region training

Profiled command, run from `baseline/episegmix/`:

```bash
./HMM/build/HMMChromSeg \
-t -m run/init.json \
-c run/train.txt -x run/train_meth.txt \
-r run/regions.txt -i 200 -e 1 -p 4 \
-o run/final_model.json -v run/viterbi.txt -d run/posterior.txt
```

## Setup

- **Binary.** Rebuilt with the same compiler (conda-forge gcc 14.4) and the same `-O3 -DNDEBUG`, plus `-g -fno-omit-frame-pointer`.
- **Correctness.** The Viterbi output is byte-identical to the committed `run/viterbi.txt`.
- **Profiler.** `perf record -F 249 --call-graph dwarf` on an AMD Ryzen AI 9 HX 370, Linux 7.2.7, sampling all threads. 48,167 samples, 99.5% of them with stacks unwound to a root.
- **Why DWARF unwinding.** Frame-pointer unwinding isn't enough here. Conda's `libMinuit2` and LLVM `libomp` are built without frame pointers, so with `fp` the Minuit2 fits (about 1/3 of CPU time) lose their callers.
- **To reproduce:** run `profiling/profile_hmmchromseg.sh <out_dir>`.

## Run

- Converged after **59 iterations** (log-likelihood -1.03734e+06).
- Wall time **52.9 s**, CPU 361% (190 s user), peak RSS 311 MB.
- Sichel parameter updates logged "Updating Sichel parameters not successful" 73 times.

## Files

| File | What |
|---|---|
| `flamegraph.svg` | Flamegraph of all threads. Open it in a browser: it's interactive (click to zoom, Ctrl-F to search). |
| `flamegraph_reverse.svg` | Inverted flamegraph that merges the hot leaf functions and shows who calls them. |
| `callgraph.svg` / `.png` / `.dot` | gprof2dot call graph. Nodes show total % (self %); nodes under 1% and edges under 0.3% are hidden. |
| `perf_report_callgraph.txt` | `perf report --children` with caller graphs. |
| `stacks.folded` | Folded stacks, to regenerate or diff graphs. |

Small artifact in `callgraph`: the `[unknown] → std::_Function_handler` back-edge comes from libm's `__fma_fma3` frames that DWARF can't unwind cleanly. It isn't a real recursion.

## Where the time goes

### Critical path (wall clock)

Measured from the main thread's samples. The main thread is OpenMP thread 0 and also runs `forward`.

| Phase | Wall | Share | Parallelism |
|---|---|---|---|
| `HMM::M_step` (distribution fits) | ~25.1 s | ~47% | `omp for` over 8 states on 4 threads, 2 states per thread |
| `forward` ‖ `backward` | ~15.3 s | ~29% | **serial**: forward runs on main, backward on a `std::thread`, and the 3 other OpenMP workers spin |
| `HMM::calculate_log_emission` | ~11.0 s | ~21% | `omp for collapse(2)`, 4 threads |
| E-step, decoding, I/O, setup | ~1.3 s | ~3% | |

### CPU time (all threads)

| Inclusive % | Function | Notes |
|---|---|---|
| 44.8 | `HMM::M_step` | |
| 31.4 | ↳ `ROOT::Minuit2::Minimize` (via `Sichel::update` 22.6, `NegativeBinomial::find_mle` 4.7, `BetaNegativeBinomial::find_mle` 4.5) | Each objective evaluation, `LogLikelihoodFunction::operator()` in `FCN.h`, scans all 181k bins: 26% self time. |
| 3.9 | ↳ `boost::math::bessel_ik` | Inside `Sichel::precalculate_pmf` |
| 24.1 | OpenMP spin-wait (`__kmp_fork_barrier` → `__kmp_wait_template`, `__kmp_hardware_timestamp`) | The 3 workers spin idle while the serial forward/backward runs. Join-barrier imbalance accounts for only 1.1%. |
| 22.7 | `HMM::calculate_log_emission` | 8.4 self, plus `lgamma` 18 total (it's recomputed per bin × state × mark) and `log` |
| 7.9 | `HMM::backward` | Mostly `log1p` and `exp` inside `lp::log_add` |
| 4.8 | `HMM::forward` | Same as backward |
| 1.2 | `HMM::E_step` | |

## Observations for a faster implementation

1. **Minuit2 objective is O(bins) per evaluation.**
   - `LogLikelihoodFunction` computes Σ_t γ_t · logpmf[x_t] over every bin, on every function and gradient evaluation.
   - Counts are small integers (max 283 in this training set, 378 genome-wide), so precomputing the weights w[c] = Σ_{t: x_t=c} γ_t once per (state, mark) makes each evaluation O(max count). That removes most of the 31%.
2. **Forward/backward are serial.**
   - There's a single region, so the region-level `omp for` gets one thread. Forward and backward each run on one core while the other workers spin.
   - Backward is ~1.65× slower than forward, so main also waits about 6 s in `join()`.
   - Fixes: hoist `log_mul(logEmission, logBeta)` out of the `j` loop, and use scaled (non-log) recursions or parallel-scan / chunked formulations.
3. **The spinning is wasted CPU.**
   - libomp's default blocktime keeps the workers spinning, which makes up 24% of CPU samples.
   - Setting `KMP_BLOCKTIME=0` or `OMP_WAIT_POLICY=passive` frees those cores, but it won't reduce wall time.
4. **Emissions recompute `lgamma` per bin.**
   - NB and BNB `log_pmf` call `lgamma` for every (bin, state, mark).
   - A per-distribution lookup table over observed count values, refreshed once per iteration, would replace it. `precalculate_log_pmf` already exists for the fits.
5. **`M_step` parallelism is capped at N = 8 states,** with every mark fitted serially inside a state. Parallelising over (state, mark) pairs, 48 tasks, would scale past 8 cores.
