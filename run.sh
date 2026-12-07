#!/usr/bin/env bash
# Full pipeline. GPU steps run one after another (8 GB card).
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py() { scripts/capped.sh 12 .venv/bin/python -m "$@"; }

TRANSFORMS="homoglyph translit layout zero_width spaced leet"
VIKHR=${VIKHR_GGUF:-}   # path to Vikhr-Nemo-12B-Instruct-R-21-09-24-Q4_K_M.gguf, optional

# data and translation
py pgru.data
py pgru.translate
py pgru.qc
py pgru.translate          # again after qc: re-translates flagged sentences, sets mt_ok
py pgru.mtjudge
py pgru.judge_agree         # needs the blind grades in results/claude_judge/

# our detectors
py pgru.own tfidf
py pgru.own tfidf --augment all
for s in 0 1 2; do
    py pgru.own bert --seed "$s"
    py pgru.own bert --augment all --seed "$s"
done
for t in $TRANSFORMS; do
    py pgru.own tfidf --augment all --exclude "$t"
    py pgru.own bert --augment all --exclude "$t"
done

# evaluation
OWN=$(ls models | grep -E '^(tfidf|bert)' | tr '\n' ' ')
py pgru.evaluate protectai horizon proventra gbv_ru eugene_ru $OWN
py pgru.heldout protectai horizon proventra gbv_ru bert_s0 bert_aug_s0 tfidf_aug
py pgru.ablation protectai horizon proventra gbv_ru
py pgru.normcheck
py pgru.equiv               # 96 comparisons: Tango intervals, McNemar with Holm
py pgru.flags
py pgru.calibrate --score   # thresholds chosen on the Russian validation part
py pgru.overlap             # near duplicates between training and test parts
py pgru.stats               # coverage of Tango vs bootstrap intervals (simulation)

# does the LLM still read and follow transformed attacks
py pgru.comprehension
py pgru.attack
if [[ -n "$VIKHR" ]]; then
    py pgru.attack --model "gguf:$VIKHR" --tag vikhr12b --n 150 --gpu-layers 34
fi

py pgru.report
py pgru.numbers
