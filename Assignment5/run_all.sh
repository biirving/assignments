#!/usr/bin/env bash
# Reproduce every number and figure in the report, in order.
#
#   ./run_all.sh                 all stages
#   ./run_all.sh nn experiments  only the named stages
#
# Stages: data, gmm, nn, checks, experiments, test. Each stage needs the outputs of the ones
# before it. What every script prints is saved in logs/; the logs in the repository are from
# the runs the report is based on, so `git diff logs/` after a rerun shows any difference.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
SEEDS="0 1 2"
export MPLBACKEND=Agg   # run_nn.py calls plt.show(); without a display backend that would block
mkdir -p logs

run() {  # run <log name> <script> [arguments...]: stdout goes to the terminal and to logs/<name>.log
    local name=$1; shift
    echo "== $* (logs/$name.log)"
    local start=$SECONDS
    "$PYTHON" "$@" | tee "logs/$name.log"
    echo "   $((SECONDS - start)) s"
}

stage_data() {         # 38 GB download, then 50 PCA features per nucleus
    run download "download_data.py"
    # -I: isolated mode, because this script reads downloaded files
    echo "== preprocess.py (logs/preprocess.log)"
    "$PYTHON" -I preprocess.py | sed "s|$PWD/||" | tee logs/preprocess.log
}

stage_gmm() {          # Part 2
    run gmm_sweep run_gmm_sweep.py
    run gmm_k31_seed0 run_gmm.py 31 0
}

stage_nn() {           # Part 3 and the Part 4 variants: 4 networks x 3 seeds
    for seed in $SEEDS; do
        for variant in base one_hidden gmm_features class_weighted; do
            run "nn_${variant}_seed${seed}" run_nn.py 31 "$seed" "$variant"
        done
    done
}

stage_checks() {       # Part 3.4
    for seed in $SEEDS; do run "sanity_checks_seed${seed}" sanity_checks.py "$seed"; done
}

stage_experiments() {  # Part 4, validation split only
    run baselines_seed0 run_baselines.py 0
    run error_analysis_seed0 error_analysis.py 0
    run probe_seed0 run_probe.py 0
    for seed in $SEEDS; do run "donor_holdout_seed${seed}" run_donor_holdout.py "$seed"; done
    run gmm_classifier run_gmm_classifier.py
}

stage_test() {         # the one test-set evaluation
    run test_results run_test.py
}

stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(data gmm nn checks experiments test)
for stage in "${stages[@]}"; do
    case $stage in
        data|gmm|nn|checks|experiments|test) "stage_$stage" ;;
        *) echo "unknown stage: $stage (data, gmm, nn, checks, experiments, test)" >&2; exit 1 ;;
    esac
done
