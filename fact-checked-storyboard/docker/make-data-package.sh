#!/bin/sh
# Makes the private data package the containers read (only on a computer that has the project's data):
#     sh docker/make-data-package.sh GRAPH.nq GALLM_DATA_FOLDER GRAPH_TABLES_FOLDER [SAVED_ANSWERS_FOLDER]
#   GRAPH.nq              the knowledge graph (knowledge_graph_2026-12-01.nq)
#   GALLM_DATA_FOLDER     the pipeline's data folder: graph_names.json, graph_names_vectors.npy, lay_names_chv.json, ...
#   GRAPH_TABLES_FOLDER   the tables the RML mapping reads (knowledge_graph/tables of the graph build)
#   SAVED_ANSWERS_FOLDER  optional: a runs folder with part2-model-calls-*.jsonl, so known questions cost no tokens
# It writes docker/private-data/ (or $DATA_DIR) and SHA256SUMS, so whoever receives the package can check it.
# The package holds UMLS content and guideline text: share it only with people who have a UMLS licence.
set -eu
if [ $# -lt 3 ] || [ ! -f "$1" ] || [ ! -d "$2" ] || [ ! -d "$3" ]; then
  echo "usage: sh docker/make-data-package.sh GRAPH.nq GALLM_DATA_FOLDER GRAPH_TABLES_FOLDER [SAVED_ANSWERS_FOLDER]" >&2
  exit 2
fi
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${DATA_DIR:-$HERE/private-data}
mkdir -p "$OUT/graph" "$OUT/gallm-data" "$OUT/graph-tables" "$OUT/runs"
echo "Copying the graph ($(du -h "$1" | cut -f1)) ..."
cp "$1" "$OUT/graph/"
cp "$2"/* "$OUT/gallm-data/"
cp -r "$3"/. "$OUT/graph-tables/"
if [ $# -ge 4 ]; then
  for f in part2-model-calls-writer.jsonl part2-model-calls-judge.jsonl; do
    if [ -f "$4/$f" ]; then cp "$4/$f" "$OUT/runs/"; fi
  done
fi
cat > "$OUT/README.txt" <<'TEXT'
Private data package of the question-to-video system (fact-checked-storyboard).
It contains UMLS content (concept names, Consumer Health Vocabulary names) and guideline sentences word for word.
Share it only with people who hold a UMLS licence, never in git or any public place.
Check it with:  sha256sum -c SHA256SUMS
TEXT
cd "$OUT" && find graph gallm-data graph-tables -type f | sort | xargs sha256sum > SHA256SUMS
echo "Done: $OUT"
du -sh "$OUT"/*
