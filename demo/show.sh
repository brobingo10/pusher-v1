#!/usr/bin/env bash
# Run from any writable working directory. Each presentation gets its own files.
set -euo pipefail

demo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "${1:-}" in
    --replay|'') ;;
    *) echo "Usage: bash demo/show.sh [--replay]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    echo "Usage: bash demo/show.sh [--replay]" >&2
    exit 2
fi

if [[ -x "$demo/../.venv/bin/pusher" ]]; then
    export PATH="$demo/../.venv/bin:$PATH"
fi
if ! command -v pusher >/dev/null; then
    echo "Install Pusher 1.4 or activate its environment first. The MP4 plays without Pusher." >&2
    exit 1
fi

run_command() {
    printf '\n$ %s\n' "$*"
    "$@"
}

if [[ ${1:-} != --replay ]]; then
    run_command pusher doctor
fi
mkdir -p results
work=$(mktemp -d results/demo-XXXXXX)
run="$work/ZrIr"
printf '\nRun directory  %s/%s\n' "$PWD" "$run"
if [[ ${1:-} == --replay ]]; then
    tar -xzf "$demo/ZrIr-evidence.tar.gz" -C "$work"
    run_command pusher summary "$run"
else
    cp "$demo/ZrIr.cif" "$work/"
    run_command pusher generate "$work/ZrIr.cif" --max-sites 48 --out "$run"
fi
run_command pusher verify "$run" --extra-q
printf '\nInspect %s/%s/\n  summary.csv    stable/    phonons/    extra-q.json\n' "$PWD" "$run"
