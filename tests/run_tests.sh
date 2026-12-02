#!/usr/bin/env bash
# Run all correctness tests: every version must match ground truth exactly.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4

cd "$(dirname "$0")/.."

DATA=data/test_small
K=10
if [[ ! -f ${DATA}_groundtruth.ivecs ]]; then
    python3 data/gen_synthetic.py --n 20000 --nq 50 --d 64 --k 100 --out "$DATA" >/dev/null
fi

mkdir -p results/tmp
fail=0

./bin/test_topk || fail=1

check() {
    local name=$1; shift
    local out=results/tmp/${name}.ivecs
    echo "== $name"
    "$@" -b ${DATA}_base.fvecs -q ${DATA}_query.fvecs -k $K -o "$out"
    python3 tools/eval_recall.py "$out" ${DATA}_groundtruth.ivecs --k $K --min-recall 1.0 || fail=1
}

for m in naive blocked; do check serial_$m ./bin/knn_serial -m $m; done

if [[ ${BLAS:-1} != 0 ]]; then check serial_gemm ./bin/knn_serial -m gemm; fi

for s in query db; do
    for m in naive blocked; do OMP_NUM_THREADS=4 check omp_${s}_$m ./bin/knn_omp -s $s -m $m; done
    if [[ ${BLAS:-1} != 0 ]]; then OMP_NUM_THREADS=4 check omp_${s}_gemm ./bin/knn_omp -s $s -m gemm; fi
done

MPIRUN="mpirun --oversubscribe"
for r in gather reduce; do
    check mpi_${r} $MPIRUN -np 3 ./bin/knn_mpi -r $r -m blocked
    OMP_NUM_THREADS=2 check hybrid_${r} $MPIRUN -np 2 ./bin/knn_hybrid -r $r -m blocked
done

if [[ -x ./bin/knn_cuda ]] && nvidia-smi >/dev/null 2>&1; then
    check cuda ./bin/knn_cuda
fi

if [[ $fail -ne 0 ]]; then echo "SOME TESTS FAILED"; exit 1; fi
echo "ALL TESTS PASSED"