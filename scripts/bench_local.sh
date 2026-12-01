set -euo pipefail
cd "$(dirname "$0")/.."

DATA=${1:-data/syn200k}
MAXW=${MAXW:-4}       # max threads / ranks
REPEAT=${REPEAT:-3}   # repeats per config (plots use the median)
TAG=${TAG:-local}
LOG=results/${TAG}.log
ARGS="-b ${DATA}_base.fvecs -q ${DATA}_query.fvecs -k 10"

if [[ ! -f ${DATA}_base.fvecs ]]; then
    python3 data/gen_synthetic.py --n 200000 --nq 1000 --d 128 --out "$DATA"
fi

# 1 2 4 ... up to MAXW (always includes MAXW)
counts() { local x=1; while (( x < MAXW )); do echo $x; x=$((x * 2)); done; echo "$MAXW"; }

: > "$LOG"
for rep in $(seq "$REPEAT"); do
    echo "== repeat $rep / $REPEAT"
    for m in naive blocked gemm; do
        ./bin/knn_serial -m $m $ARGS | tee -a "$LOG"
    done
    for t in $(counts); do
        for s in query db; do
            OMP_NUM_THREADS=$t ./bin/knn_omp -s $s -m gemm $ARGS | tee -a "$LOG"
        done
    done
    for p in $(counts); do
        for r in gather reduce; do
            mpirun --oversubscribe -np "$p" ./bin/knn_mpi -r $r -m gemm $ARGS | tee -a "$LOG"
        done
    done
done

python3 tools/parse_results.py "$LOG" -o "results/${TAG}.csv" --tag machine="$TAG"
python3 analysis/plot.py "results/${TAG}.csv" --prefix "$TAG"