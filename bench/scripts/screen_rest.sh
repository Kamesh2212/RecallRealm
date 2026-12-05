#!/usr/bin/env bash
# Remaining screening runs (the others finished; see results/*/recipe_*.summary.json).
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
run() { echo ">>> $*"; $PY -m rrbench.run "$@" 2>&1 | grep -A9 "^== " | grep "^==\|@1 \|@5 \|@10\|PRIMARY\|p50"; }
run --system "recipe:embed=bge-base" --dataset longmemeval --limit 100 --tag screen
for r in "recipe:embed=bge-base,bm25=1" "recipe:embed=bge-base,bm25=1,chunk=800" \
         "recipe:embed=bge-base,bm25=1,chunk=800,rerank=ms-minilm" \
         "recipe:embed=bge-base,bm25=1,chunk=800,rerank=bge-rerank"; do
  run --system "$r" --dataset longmemeval --limit 100 --tag screen
  run --system "$r" --dataset locomo --granularity dialog
done
echo DONE
