# Ascend Triton 离线 Docker 迁移

本方案对应 `../ONBOARDING.md` 的 resident + KernelGYM + Megatron 流程。
迁移包包括训练镜像（代码、venv、本地 editable 依赖源码、默认两个模型和样例 parquet）、resident 镜像、KernelGYM 镜像，以及 resident 挂载的 agent 项目。
训练与 resident 分容器，在目标机通过本机 Docker 通信，不再使用 `10.1.30.41` 或 SSH。

目标机需要 **aarch64 Linux + 同系列 Ascend 硬件（当前基础镜像为 A3）+ 兼容 CANN 9.1.0 的 Ascend 驱动 + Docker**。
驱动、NPU 设备由目标宿主机提供。Smoke 默认 2 卡；4B 默认 16 卡。
模型会使迁移包达到数十 GB，构建和导出需为镜像、快照和 tar 分别预留空间。

## 源机器制作

在仓库根运行。输出目录可放在 `runtime/`（不会递归进入快照）。

```bash
PY=/home/naie/work/lib/py/venv/bin/python
DATA=/home/naie/work/input/input/data/uni_agent/ascend_triton_rl_smoke_20261009152557/train.parquet
OUT=$PWD/runtime/ascend-docker-bundle
$PY examples/ascend_triton/docker/snapshot.py --output "$OUT" --data "$DATA" --check-only
$PY examples/ascend_triton/docker/snapshot.py --output "$OUT" --data "$DATA" --cann-from-base
```

`--cann-from-base` 使用基础镜像内的 CANN/NNAL，适用于当前 CANN 目录不可读的环境。
省略该选项将完整归档本机 CANN/NNAL，需要对全部文件有读取权限。
快照会保留本地未提交代码；排除 `.git`、`runtime`、`.ssh`、`.aws`、`.env*` 等。
不要直接打包整个 HOME。跨架构不能直接迁移此环境。

基础镜像必须匹配原环境。已在当前远端发现的匹配版本为：

```bash
export BASE_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/mindspeed-llm:v26.1.0-cann9.1.0-torch_npu2.7.1.post8-a3-openeuler24.03-py3.12
```

将可在该 arm64 基础镜像运行的 Docker CLI 放到 `$OUT/docker` 并 `chmod +x`。
当前 `/home/naie/.local/bin/docker` 是 SSH 代理，不能复制进去。
然后执行（本地 CLI 或现有 SSH Docker 代理均可；构建上下文和镜像通过标准输入输出传输）：

```bash
bash examples/ascend_triton/docker/build.sh "$OUT"
# 等待当前 episode 结束后导出服务。默认不会暂停已有容器。
bash examples/ascend_triton/docker/export-services.sh "$OUT"
cp examples/ascend_triton/docker/run.sh "$OUT/"
cp examples/ascend_triton/docker/README.md "$OUT/"
```

`docker commit` 不包含 bind mount，因此 `resident-assets/agent` 单独导出。
`*.inspect.json` 用于核对原配置，传输前按实际内容检查是否含内部凭证。
导出必须成功生成 SHA256 文件；`.partial` / `.incomplete` 不能用于部署。
目标机只需 `training.tar`、`services.tar`、校验文件、`resident-assets/`、`run.sh`，
无需携带 `environment.tar`、基础镜像或访问 Python/npm 仓库。

## 目标机导入与运行

将上述交付文件复制到目标机的同一目录，使用目标机本地 Docker：

```bash
sha256sum -c training.tar.sha256
sha256sum -c services.tar.sha256
docker load -i training.tar
docker load -i services.tar
export RESIDENT_ASSETS=$PWD/resident-assets
bash run.sh services
# 等待 KernelGYM worker 启动
curl --fail http://127.0.0.1:19001/
bash run.sh check
bash run.sh smoke
```

`run.sh` 启动服务时使用固定容器名；同名已有容器时会退出，先核对已有实例。
KernelGYM 直接暴露到 19001，不迁移原来的平台路由器；独立 Redis 使用 16379，避免与训练 Ray 6379 冲突。
容器均使用 host 网络，因此任务会直接访问同机 Gateway，不需要 SSH 反向隧道。
Docker socket 用于 attach resident，运行账号需有 Docker 权限。
启动参数与当前已验证容器一致，使用 privileged 访问 Ascend 设备，并解除旧版 Docker seccomp 对线程创建的限制。

训练日志和 checkpoint 持久化到 `${OUTPUT_DIR:-$PWD/ascend-output}`。
入口会跟随 Ray job 日志并等待实际任务结束，避免原训练脚本 `--no-wait` 返回后容器退出杀死 Ray。
Smoke 完成后检查 `ascend-output/ckpts/**/global_step_1` 和日志中的 reward；提交成功不等于训练成功。

选择设备和运行多步：

```bash
ASCEND_RT_VISIBLE_DEVICES=2,3 NGPUS_PER_NODE=2 bash run.sh smoke
# 保持原 recipe 的 TP=2、PP=4 默认拓扑
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
NGPUS_PER_NODE=16 bash run.sh multistep
```

`KERNELGYM_DEVICES='[0]' bash run.sh services` 可指定评测卡。
评测和训练共享物理 NPU 时需要规划显存；有条件时使用独立评测卡/机器。
外部评测服务可通过 `KERNELGYM_URL` 覆盖地址。

多步脚本以当前工作区实际内容为准；当前已有本地修改将保存到镜像，不会强行恢复 ONBOARDING 中的旧版本。
镜像应先通过导入预检，再运行 NPU smoke，最后多步训练。
