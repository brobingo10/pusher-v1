#!/usr/bin/env bash
# Fetch only the external, pinned foundation model. Refuse to replace a different file.
set -euo pipefail
cd "$(dirname "$0")/.."
target=models/TACE-OAM-L.pt
if [[ ! -f "$target" ]]; then
    partial=$(mktemp models/TACE-OAM-L.pt.XXXXXX.part)
    trap 'rm -f "$partial"' EXIT
    curl --fail --location --retry 4 --output "$partial" \
        'https://huggingface.co/xvzemin/tace-foundations/resolve/aa4a36a9f6a4d68d3090c0b568a7d42b8b4ef7d9/TACE-OAM-L.pt'
    digest=$(awk '$2=="models/TACE-OAM-L.pt"{print $1}' models/SHA256SUMS)
    printf '%s  %s\n' "$digest" "$partial" | sha256sum --check
    mv "$partial" "$target"
fi
sha256sum --check models/SHA256SUMS
