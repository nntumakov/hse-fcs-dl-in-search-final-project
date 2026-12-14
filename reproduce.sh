#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/experiments"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=20260605

run_notebooks() {
    local n id
    for n in "$@"; do
        printf -v id '%03d' "$n"
        python -m nbconvert --to notebook --execute --inplace \
            --ExecutePreprocessor.timeout=-1 notebooks/*/"$id"-*.ipynb
    done
}

run_notebooks {1..24}
python -m src.evaluation.final_cost
run_notebooks 26 27 29
python -m src.evaluation.pool
run_notebooks 25 28
