#!/bin/zsh
# Same pipeline as run_model_v2.sh, but the six independent tasks run at the same time.
# A task already running for this model (from an earlier driver) is waited for, not restarted.
# Usage: WORKERS=24 scripts/run_model_v2_parallel.sh <model_key>   (logs in run_logs/<model>_<step>.log)
set -u
m=$1
cd "${0:A:h}/.."
py=.venv/bin/python
w=(--workers ${WORKERS:-8})
mkdir -p run_logs
tasks=(t6_error_detection t5_selective_deferral t2_confidence_wagering t7_consistency t3_source_monitoring t4_strategy_switching)
running() { pgrep -f "tasks/$1/run_v2.py $m " >/dev/null }
for t in $tasks; do
  running $t || { $py tasks/$t/run_v2.py $m "${w[@]}" >> run_logs/${m}_$t.log 2>&1 & }
done
wait
for t in $tasks; do while running $t; do sleep 30; done; done   # jobs started by an earlier driver
$py tasks/t6_error_detection/score_v2_phase1.py $m > run_logs/${m}_score.log 2>&1
$py tasks/t6_error_detection/run_v2_control2.py $m "${w[@]}" > run_logs/${m}_control2.log 2>&1 &
$py tasks/t8_loop/run_v3.py $m "${w[@]}" > run_logs/${m}_loop.log 2>&1 &
$py tasks/t5_selective_deferral/run_v2.py $m "${w[@]}" --counterfactual > run_logs/${m}_counterfactual.log 2>&1 &
wait
for t in $tasks; do
  $py tasks/$t/run_v2.py $m "${w[@]}" >> run_logs/${m}_$t.log 2>&1 &   # resumable: reruns only "error" records
done
wait
echo "DONE $m" > run_logs/${m}_DONE
