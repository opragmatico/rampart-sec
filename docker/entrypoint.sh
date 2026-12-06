#!/bin/sh
# Index the corpus, then serve. Indexing is incremental: unchanged documents are skipped, so a restart embeds
# nothing. A failed index does not stop the service; /readyz reports not_ready until POST /v1/corpus/index
# succeeds. RAMPART_SKIP_INDEX=1 skips the step.
set -e
if [ "${RAMPART_SKIP_INDEX:-0}" != "1" ]; then
  python -m rampart.rag.ingest || echo "rampart: indexing failed; the service starts not_ready (POST /v1/corpus/index to retry)" >&2
fi
exec python -m rampart.api
