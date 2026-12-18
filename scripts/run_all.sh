#!/usr/bin/env bash
# Full reproduction: build -> traces -> train v1 (off-policy) -> DAgger round -> train v2 (on-policy)
#                    -> tests -> evaluate on a never-tuned seed -> ablation -> plots.
# Usage: bash scripts/run_all.sh            (defaults: 1M-access traces, 20 trees, 16 samples)
#        TREES=40 SAMPLES=32 bash scripts/run_all.sh
#
# Seeds: 1 = training traces, 2 = development (model-selection decisions were made on it),
#        3 = final evaluation, never used for any decision.
set -euo pipefail
cd "$(dirname "$0")/.."

TREES=${TREES:-20}          # boosted trees used at eviction time (a prefix of the trained ensemble)
SAMPLES=${SAMPLES:-16}      # resident objects sampled per eviction
CAPS=${CAPS:-1000,5000,20000}
EVAL_SEED=${EVAL_SEED:-3}
TRAIN_WL="zipf scan shift loop"            # 'life' is deliberately held out of training
ALL_WL="zipf scan shift loop life"
POLICIES=lru,fifo,lfu,arc,wtinylfu,slru,oracle,learned,opt

make -s
python3 python/gen_traces.py --seeds 1 2 3
mkdir -p data/rows data/onpolicy results

echo "== v1: off-policy model (random (object, age) pairs from the training traces) =="
for w in $TRAIN_WL; do
  for s in 1 2; do ./build/cachesim dump --trace data/$w.seed$s.bin --out data/rows/$w.seed$s.rows.bin --seed $((s+10)); done
done
python3 python/train.py \
  --train $(for w in $TRAIN_WL; do echo data/rows/$w.seed1.rows.bin; done) \
  --test  $(for w in $TRAIN_WL; do echo data/rows/$w.seed2.rows.bin; done) \
  --model-out results/model_offpolicy.txt --metrics-out results/train_metrics_offpolicy.json

echo "== v2: one DAgger round (features+true labels at real eviction events of the v1-driven cache) =="
rm -f data/onpolicy/*.bin
for w in $TRAIN_WL; do
  for c in 1000 5000 20000; do
    ./build/cachesim dump-evict --trace data/$w.seed1.bin --capacity $c --driver learned --model results/model_offpolicy.txt \
        --max-trees 10 --samples 32 --keep 0.2 --per-evict 2 --out data/onpolicy/train.$w.bin --append
  done
  ./build/cachesim dump-evict --trace data/$w.seed2.bin --capacity 5000 --driver learned --model results/model_offpolicy.txt \
      --max-trees 10 --samples 32 --keep 0.2 --per-evict 2 --out data/onpolicy/test.$w.bin
done
python3 python/train.py \
  --train $(for w in $TRAIN_WL; do echo data/onpolicy/train.$w.bin; done) \
  --test  $(for w in $TRAIN_WL; do echo data/onpolicy/test.$w.bin; done) \
  --model-out results/model_onpolicy.txt --metrics-out results/train_metrics_onpolicy.json

python3 tests/test_policies.py
python3 tests/test_parity.py

echo "== final evaluation on seed $EVAL_SEED (two workloads at a time; 2 cores) =="
rm -f results/part.*.csv results/part_v1.*.csv
i=0
for w in $ALL_WL; do
  ( ./build/cachesim sim --trace data/$w.seed$EVAL_SEED.bin --name $w --capacity $CAPS --policies $POLICIES \
        --model results/model_onpolicy.txt --max-trees $TREES --samples $SAMPLES --check > results/part.$w.csv
    ./build/cachesim sim --trace data/$w.seed$EVAL_SEED.bin --name $w --capacity $CAPS --policies learned \
        --model results/model_offpolicy.txt --max-trees $TREES --samples $SAMPLES > results/part_v1.$w.csv ) &
  i=$((i+1)); if (( i % 2 == 0 )); then wait; fi
done
wait
HDR="workload,policy,capacity,accesses,hits,hit_rate,seconds,mops,evictions,decision_ns"
echo $HDR > results/results.csv;            for w in $ALL_WL; do cat results/part.$w.csv    >> results/results.csv;            rm results/part.$w.csv; done
echo $HDR > results/results_offpolicy.csv;  for w in $ALL_WL; do cat results/part_v1.$w.csv >> results/results_offpolicy.csv; rm results/part_v1.$w.csv; done

python3 python/ablation.py --seed $EVAL_SEED --model results/model_onpolicy.txt
python3 python/plot.py
echo "done -> results/{results.csv,results_offpolicy.csv,ablation.csv,hit_rates.png,tradeoff.png,summary.md}"
