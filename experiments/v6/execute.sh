#!/usr/bin/env bash
# Use bash, not sh. Only the private RUN directory and its return archive are written.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
: "${V6_RUN:?Set V6_RUN to a fresh absolute directory outside the checkout, or the same directory to resume}"
[[ "$V6_RUN" = /* && "$V6_RUN" != / && ! -L "$V6_RUN" ]] || exit 2
export PYTHONDONTWRITEBYTECODE=1
export V6_POLICY_URL="${V6_POLICY_URL:-http://127.0.0.1:8000/v1}"
export KERNELGYM_SERVER_URL="${KERNELGYM_SERVER_URL:-http://10.1.30.41:19001}"
stage="${1:-all}"
pack() {
    if [[ -d "$V6_RUN/return" ]]; then
        tar -C "$V6_RUN" -czf "$V6_RUN/v6_return.tar.gz" return
        sha256sum "$V6_RUN/v6_return.tar.gz"
    fi
}
trap pack EXIT
run_stage() {
    python3 -B -m experiments.v6.run "$1" --run "$V6_RUN" --hours "$2"
}
case "$stage" in
    prepare) run_stage prepare 1 ;;
    smoke) run_stage smoke 2 ;;
    generate) run_stage generate 24 ;;
    evaluate) run_stage evaluate 24 ;;
    all)
        if [[ ! -f "$V6_RUN/return/manifest.json" ]]; then run_stage prepare 1; fi
        if [[ ! -f "$V6_RUN/return/freeze.json" ]]; then
            run_stage smoke 2
            run_stage generate 24
        fi
        run_stage evaluate 24
        ;;
    pack) ;;
    *) echo 'Expected prepare|smoke|generate|evaluate|all|pack' >&2; exit 2 ;;
esac
