#!/usr/bin/env bash
# Run on the destination Ascend host, using its LOCAL Docker CLI.
set -euo pipefail
mode=${1:-check}
shift || true
image=${TRAINING_IMAGE:-uni-agent-ascend-training:offline}
output=${OUTPUT_DIR:-$PWD/ascend-output}
mkdir -p "$output"
output=$(cd "$output" && pwd)
devices=()
for dev in /dev/davinci[0-9]* /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    [[ ! -e "$dev" ]] || devices+=(--device "$dev")
done
((${#devices[@]})) || { echo 'No Ascend devices on this host' >&2; exit 1; }
mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro)
for file in /usr/local/dcmi /usr/local/bin/npu-smi /etc/ascend_install.info /etc/hccn.conf; do
    [[ ! -e "$file" ]] || mounts+=(-v "$file:$file:ro")
done
if [[ "$mode" == services ]]; then
    test -d "${RESIDENT_ASSETS:?Set RESIDENT_ASSETS to the extracted resident-assets directory}/agent"
    docker run -d --name uni-agent-resident --network host --privileged --security-opt seccomp=unconfined --shm-size 16g \
        "${devices[@]}" "${mounts[@]}" \
        -v "$RESIDENT_ASSETS:/mnt/model/lientong/AscendKernelBench" \
        --entrypoint /bin/sleep "${RESIDENT_IMAGE:-uni-agent-ascend-resident:offline}" infinity
    docker run -d --name uni-agent-kernelgym --network host --privileged --security-opt seccomp=unconfined --shm-size 16g \
        "${devices[@]}" "${mounts[@]}" \
        -e API_PORT=19001 -e REDIS_PORT=16379 \
        -e GPU_DEVICES="${KERNELGYM_DEVICES:-[0]}" \
        "${KERNELGYM_IMAGE:-uni-agent-kernelgym:offline}"
    for ((attempt = 0; attempt < 60; attempt++)); do
        if docker exec uni-agent-kernelgym python -c \
            'import urllib.request; urllib.request.urlopen("http://127.0.0.1:19001/", timeout=2).read()' >/dev/null 2>&1; then
            echo 'KernelGYM is ready at http://127.0.0.1:19001'
            exit 0
        fi
        sleep 2
    done
    docker logs --tail 50 uni-agent-kernelgym
    echo 'KernelGYM failed to become ready' >&2
    exit 1
fi
test -S /var/run/docker.sock
if [[ "$mode" == multistep ]]; then
    default_npus=16
else
    default_npus=2
fi
num_npus=${NGPUS_PER_NODE:-$default_npus}
visible_devices=${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 "$((num_npus - 1))")}
# The CLI must exist IN the image. Do not bind a host binary with unknown ABI.
docker run --rm --network host --privileged --security-opt seccomp=unconfined --shm-size 64g \
    "${devices[@]}" "${mounts[@]}" \
    -v /var/run/docker.sock:/var/run/docker.sock \
    -v "$output:/home/work/user-job-dir/app/input" \
    -e ASCEND_RT_VISIBLE_DEVICES="$visible_devices" \
    -e NGPUS_PER_NODE="$num_npus" \
    -e KERNELGYM_URL="${KERNELGYM_URL:-http://127.0.0.1:19001}" \
    "$image" "$mode" "$@"
