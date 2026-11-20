#!/usr/bin/env bash
# Run on the SOURCE resident Docker host. commit does NOT capture bind mounts.
set -euo pipefail
out=${1:?Usage: bash export-services.sh /absolute/output-directory}
mkdir -p "$out/resident-assets"
docker inspect uni-agent-resident > "$out/resident.inspect.json"
docker inspect orchdeck-sandbox-backend > "$out/kernelgym.inspect.json"
# Avoid capturing ~/.claude credentials; only project files are needed.
docker exec uni-agent-resident tar -C /mnt/model/lientong/AscendKernelBench \
    --exclude=.git --exclude=agent/.claude/settings.local.json \
    -cf - agent | tar -C "$out/resident-assets" -xf -
# Running services are not paused; use this when no episodes are active.
docker commit --pause=false uni-agent-resident uni-agent-ascend-resident:offline
docker commit --pause=false orchdeck-sandbox-backend uni-agent-kernelgym:offline
docker save uni-agent-ascend-resident:offline uni-agent-kernelgym:offline > "$out/services.tar.partial"
mv "$out/services.tar.partial" "$out/services.tar"
(cd "$out" && sha256sum services.tar > services.tar.sha256)
