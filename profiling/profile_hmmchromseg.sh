#!/bin/bash
# Profile EpiSegMix HMMChromSeg with perf (DWARF unwinding) and produce a flamegraph + call graph.
#
# Usage: profiling/profile_hmmchromseg.sh <out_dir>
# Needs: perf, graphviz (dot), FlameGraph checkout ($FLAMEGRAPH_DIR), gprof2dot (pip).
# Run inside the episegmix conda env so the same compiler/ROOT/Boost are used.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
EPI=$REPO/baseline/episegmix
OUT=$(realpath -m "${1:?usage: $0 <out_dir>}")
FLAMEGRAPH_DIR=${FLAMEGRAPH_DIR:?set FLAMEGRAPH_DIR to a https://github.com/brendangregg/FlameGraph checkout}
mkdir -p "$OUT/build" "$OUT/run"

# Same Release optimisation as HMM/build (-O3 -DNDEBUG), plus symbols and frame pointers.
cmake -S "$EPI/HMM" -B "$OUT/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -g -fno-omit-frame-pointer -mno-omit-leaf-frame-pointer" > "$OUT/cmake.log"
make -C "$OUT/build" -j "$(nproc)" HMMChromSeg > "$OUT/make.log"

# DWARF unwinding is required: conda's libMinuit2 and libomp have no frame pointers,
# so --call-graph fp detaches the Minuit2 fits (~1/3 of CPU time) from their callers.
cd "$EPI"
perf record -F 249 --call-graph dwarf,32768 -o "$OUT/perf.data" -- \
    "$OUT/build/HMMChromSeg" \
    -t -m run/init.json \
    -c run/train.txt -x run/train_meth.txt \
    -r run/regions.txt -i 200 -e 1 -p 4 \
    -o "$OUT/run/final_model.json" -v "$OUT/run/viterbi.txt" -d "$OUT/run/posterior.txt" \
    > "$OUT/run.log" 2> "$OUT/run.err"

perf script -i "$OUT/perf.data" --no-inline > "$OUT/perf.script"
"$FLAMEGRAPH_DIR/stackcollapse-perf.pl" "$OUT/perf.script" | grep '^HMMChromSeg;' | sed 's/^HMMChromSeg;//' > "$OUT/stacks.folded"
"$FLAMEGRAPH_DIR/flamegraph.pl" --title "HMMChromSeg training" --width 1800 --minwidth 0.2 \
    "$OUT/stacks.folded" > "$OUT/flamegraph.svg"
"$FLAMEGRAPH_DIR/flamegraph.pl" --title "HMMChromSeg training (reversed)" --reverse --inverted --width 1800 --minwidth 0.2 \
    "$OUT/stacks.folded" > "$OUT/flamegraph_reverse.svg"
python3 -m gprof2dot -f collapse --node-thres 1.0 --edge-thres 0.3 -s "$OUT/stacks.folded" > "$OUT/callgraph.dot"
dot -Tsvg "$OUT/callgraph.dot" -o "$OUT/callgraph.svg"
dot -Tpng -Gdpi=100 "$OUT/callgraph.dot" -o "$OUT/callgraph.png"
perf report -i "$OUT/perf.data" --no-inline --children --sort symbol --stdio --percent-limit 1 \
    -g caller,1,function,percent --max-stack 64 > "$OUT/perf_report_callgraph.txt" 2>/dev/null
echo "Done: $OUT"
