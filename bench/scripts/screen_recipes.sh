#!/usr/bin/env bash
# Re-runs that lost their summary, then RecallRealm recipe screening.
# Screening set: LongMemEval questions 0-99 and LoCoMo at dialog level.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
run() { echo ">>> $*"; $PY -m rrbench.run "$@" 2>&1 | grep -A9 "^== " | grep "^==\|@1 \|@5 \|@10\|PRIMARY\|p50"; }

if [ "${SKIP_RERUNS:-0}" != 1 ]; then
  run --system rag-minilm --dataset locomo --granularity session
  run --system rag-minilm --dataset longmemeval
fi

RECIPES=(
  "recipe:embed=bge-small"
  "recipe:embed=bge-base"
  "recipe:embed=minilm,bm25=1"
  "recipe:embed=bge-base,bm25=1"
  "recipe:embed=bge-base,bm25=1,chunk=800"
  "recipe:embed=bge-base,bm25=1,chunk=800,rerank=ms-minilm"
  "recipe:embed=bge-base,bm25=1,chunk=800,rerank=bge-rerank"
)
for r in "${RECIPES[@]:${START:-0}}"; do
  run --system "$r" --dataset longmemeval --limit 100 --tag screen
  run --system "$r" --dataset locomo --granularity dialog
done
echo DONE
