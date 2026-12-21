#!/bin/bash
# Copies the claim lines workers left in their scratch folder, for the scorecard's claims_scratch_only measure.
# Read-only toward Cairn and the containers. Usage (in the WSL distribution that runs the workers):
#   cairn_collect_scratch.sh OUT_DIR PROJECT_ID [PROJECT_ID...]
# Writes OUT_DIR/<project>.jsonl once per project, only when its container still exists. A project with no file is
# "unknown" in the scorecard, never "nothing left behind". Name only approved projects: the lines are copied as they are.
set -u
OUT="${1:?OUT_DIR}"; shift
mkdir -p "$OUT"
for P in "$@"; do
  [[ "$P" =~ ^proj_[0-9]+$ ]] || { echo "skipped $P: not a project id" >&2; continue; }
  [ -e "$OUT/$P.jsonl" ] && continue
  T=$(mktemp -d)
  # /tmp is where the workers write; a tar stream keeps the container's files out of this file system
  if timeout 120 docker cp "cairn-dispatch-$P:/tmp" - > "$T/tmp.tar" 2>/dev/null; then
    timeout 60 tar -xOf "$T/tmp.tar" --wildcards 'tmp/cairn-explore-*/*.jsonl' > "$T/lines" 2>/dev/null || true
    mv -f "$T/lines" "$OUT/$P.jsonl.tmp" && mv -f "$OUT/$P.jsonl.tmp" "$OUT/$P.jsonl"
  else
    echo "skipped $P: no container" >&2
  fi
  rm -rf "$T"
done
