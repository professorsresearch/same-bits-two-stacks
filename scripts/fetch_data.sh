#!/usr/bin/env bash
# Fetch the perplexity dataset and verify it against the pinned hash.
#
# The dataset of record (see bench.toml [dataset] for provenance) is assembled
# from the Hugging Face Salesforce/wikitext parquet mirror of wikitext-2-raw-v1,
# test split: every non-empty row already ends in "\n"; each empty row is a
# blank line and contributes exactly one "\n". The canonical S3 zip was
# unreachable from the build machine, so the assembled file — hash-pinned —
# is what both stacks use. The dataset is CC BY-SA and is NEVER committed.
#
# Requires: python3 with pyarrow (pip install pyarrow) — used once, here only.
set -euo pipefail
cd "$(dirname "$0")/.."

EXPECTED="7952b062817620ac99b47296dc945942b55068d0e85baf1f95f300c7ad1480ef"
PARQUET_SHA="5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
mkdir -p data

if [ -f data/wiki.test.raw ] && echo "$EXPECTED  data/wiki.test.raw" | sha256sum -c - >/dev/null 2>&1; then
  echo "dataset already present and hash-verified"
  exit 0
fi

curl -L --retry 3 -o data/wikitext-2-test.parquet \
  "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"
echo "$PARQUET_SHA  data/wikitext-2-test.parquet" | sha256sum -c -

python3 - <<'EOF'
import pyarrow.parquet as pq
rows = pq.read_table('data/wikitext-2-test.parquet').column('text').to_pylist()
data = "".join(r if r != '' else '\n' for r in rows).encode('utf-8')
open('data/wiki.test.raw', 'wb').write(data)
print(f"assembled wiki.test.raw: {len(data)} bytes from {len(rows)} rows")
EOF

echo "$EXPECTED  data/wiki.test.raw" | sha256sum -c -
echo "dataset OK"
