#!/usr/bin/env bash
set -euo pipefail
context=${1:?Usage: BASE_IMAGE=... bash build.sh /snapshot-directory}
: "${BASE_IMAGE:?Use the original training-node base image (same OS/CANN/Python ABI)}"
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
test -s "$context/environment.tar"
cp "$script_dir/Dockerfile" "$context/Dockerfile"
cp "$script_dir/entrypoint.sh" "$context/entrypoint.sh"
# Supply an arm64 Docker CLI compatible with the base image in the offline context. It is required
# because /home/naie/.local/bin/docker is an SSH proxy, not a real Docker CLI.
test -x "$context/docker" || { echo 'Put a compatible aarch64 Docker CLI at CONTEXT/docker' >&2; exit 1; }
cat >> "$context/Dockerfile" <<'DOCKER_EXTRA'
COPY docker /usr/bin/docker
COPY entrypoint.sh /home/work/user-job-dir/app/lib/py/uni-agent/examples/ascend_triton/docker/entrypoint.sh
RUN OPENBLAS_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c "import ray, torch, yaml, importlib.util; import uni_agent; assert importlib.util.find_spec('torch_npu')"
DOCKER_EXTRA
tar -C "$context" -cf - Dockerfile docker entrypoint.sh environment.tar | docker build --build-arg "BASE_IMAGE=$BASE_IMAGE" -t uni-agent-ascend-training:offline -
docker save uni-agent-ascend-training:offline > "$context/training.tar.partial"
mv "$context/training.tar.partial" "$context/training.tar"
(cd "$context" && sha256sum training.tar > training.tar.sha256)
