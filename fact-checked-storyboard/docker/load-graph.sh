#!/bin/sh
# Runs once, in the GraphDB image, before GraphDB starts: loads the knowledge graph into repository dec1_guideline with
# the same settings as on the laptop (graphdb/dec1_guideline-config.ttl: GraphDB 11.3.3, ruleset rdfsplus-optimized).
# The queries rely on that ruleset (a TreatmentClaim also counts as a ConditionClaim), so the settings must not change.
# If the repository is already there (a second start), nothing is done.
set -eu
REPO=dec1_guideline
if [ -d "/opt/graphdb/home/data/repositories/$REPO/storage" ]; then
  echo "Repository $REPO is already loaded; nothing to do."
  exit 0
fi
set -- /import/*.nq
if [ ! -f "$1" ]; then
  echo "No .nq file in the data package's graph folder (mounted at /import). See docker/README.md, step 2." >&2
  exit 1
fi
echo "Loading $* into repository $REPO (about 4.5 million triples, with the ruleset's inferences; several minutes) ..."
# "load", not "preload": preload skips inference, and the queries need the inferred statements (e.g. the class
# hierarchy of claims). Stop on any error instead of loading part of the file. -Dgraphdb.home: the server's home (the
# image starts the server with it); without it the tool writes into its own default folder, which the server never reads.
/opt/graphdb/dist/bin/importrdf -Dgraphdb.home=/opt/graphdb/home load --force --mode parallel --stop-on-error \
  -c /config/dec1_guideline-config.ttl "$@"
echo "Loaded."
