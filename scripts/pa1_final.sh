#!/usr/bin/env bash
# Official PA1 run with the configuration frozen on 04/12/2026 (README_PA1.md). Two parallel streams.
set -e
PY=${PY:-python3}
export PA1_OUT=${PA1_OUT:-outputs/PA1_final}
S2=configs/pa1/final_stage2.yaml
stream1() {
  for seed in 42 43 44; do
    $PY scripts/pa1_run.py --exp EA_lcebm --seed $seed --stage2-overrides $S2
    for ab in EC_dispersion_only ED_losses_only; do
      mkdir -p $PA1_OUT/$ab/seed$seed/stage1
      cp $PA1_OUT/EA_lcebm/seed$seed/stage1/best.pt $PA1_OUT/$ab/seed$seed/stage1/best.pt
      $PY scripts/pa1_run.py --exp $ab --seed $seed --stages 2 --stage2-overrides $S2,configs/pa1/ablation_${ab}.yaml
    done
  done
  $PY scripts/pa1_run.py --exp EE_nophysics --baseline-mode none --seed 44 --stage2-overrides $S2
}
stream2() {
  for seed in 42 43 44; do
    $PY scripts/pa1_run.py --exp EB_gaussian --variant gaussian_latent --seed $seed --stage2-overrides $S2
    $PY scripts/pa1_run.py --exp B3_deterministic --variant deterministic --stages 1 --seed $seed --overrides configs/pa1/B3_deterministic.yaml
  done
  for seed in 42 43; do
    $PY scripts/pa1_run.py --exp EE_nophysics --baseline-mode none --seed $seed --stage2-overrides $S2
  done
}
stream1 > $PA1_OUT.stream1.log 2>&1 &
p1=$!
stream2 > $PA1_OUT.stream2.log 2>&1 &
p2=$!
wait $p1; wait $p2
echo TRAIN_DONE
