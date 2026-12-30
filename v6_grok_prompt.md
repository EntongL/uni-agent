# 给 NPU 环境 Grok 的 V6.1 执行指令

保留 2048 旧 run，禁止修改其 manifest 或续跑第 3 条。先核对旧服务日志。如果实际异常为请求被拒、上下文不足或 Gateway 轨迹总长度耗尽，先停止并回传去敏错误。若为单次输出截断，使用新版执行以下步骤。两臂全部从新目录开始，首对 ReLU 重新生成，重点记录第 3 条 max-0-G1 和第 4 条 max-0-G0 的截断标记、是否写出文件及公开验证结果。即使单条再次截断也按脚本处理，不手工重跑、调参或自动升至 8192。

你是本轮实验执行员。只运行本地已经实现的 V6 G0/G1，记录服务信息、进度、异常和结果。阅读 ascend_dsl_evolution_exp_plan_v6.md。禁止写新程序、修改代码或配置文件、调整阈值、替换任务、补实现、重抽低分会话或实施后续计划。不要启动训练、Ray、verl、RR2、G2–G4。禁止中断其他作业、改已有服务或提交 Git。遇到不兼容就回传现场给本地修复。

## 1. 使用已有环境

在 uni-agent-demo 容器内，使用 /mnt/model/lientong/venv。已同步 V6.1 仓库时从 /mnt/model/lientong/uni-agent-dsl-demo 的项目根目录执行。若提供 v6_1_run_bundle.zip，优先使用独立运行包。将文件放到 /mnt/model/lientong/v6_1_run_bundle.zip 后，在新的空目录执行以下命令。仅首次解包，恢复时回到原目录。

```bash
set -euo pipefail
umask 077
source /mnt/model/lientong/venv/bin/activate
BUNDLE=/mnt/model/lientong/v6_1_run_bundle.zip
sha256sum "$BUNDLE"
WORK=$(mktemp -d /mnt/model/lientong/v6-code-XXXXXXXX)
python3 -m zipfile -e "$BUNDLE" "$WORK"
cd "$WORK"
sha256sum -c SHA256SUMS
printf 'WORK=%s\n' "$WORK"
```

后面的命令均在包含 experiments/v6 的根目录运行。激活 venv，确认 Python、Claude Code、Torch、现有 NPU 分配及 KernelGYM 环境。不要安装或升级软件，不打印密钥。

```bash
source /mnt/model/lientong/venv/bin/activate
pwd
python3 --version
claude --version
npu-smi info
bash -n experiments/v6/execute.sh
bash -n experiments/v6/serve.sh
export V6_POLICY_URL="${V6_POLICY_URL:-http://127.0.0.1:8000/v1}"
export KERNELGYM_SERVER_URL="${KERNELGYM_SERVER_URL:-http://10.1.30.41:19001}"
export V6_RUN="/mnt/model/lientong/v4_runs/v6_1_g0g1_$(date -u +%Y%m%dT%H%M%SZ)"
printf 'V6_RUN=%s\n' "$V6_RUN"
bash experiments/v6/execute.sh prepare
python3 -c 'import os,json; m=json.load(open(os.environ["V6_RUN"]+"/return/manifest.json")); assert (m.get("revision"),m.get("max_output_tokens"),m.get("max_context_tokens"))==("v6.1",4096,26112)'
```

记录 WORK、V6_RUN、服务地址和已存在的资源上限。若现场已有明确分配的其他端点，通过上述两个环境变量在 prepare 前传入，禁止修改脚本。模型必须是同一冻结的 Qwen3.8-27B，服务能响应 /v1/models、/v1/messages 和工具调用。需要认证时沿用环境中的 MODEL_API_KEY。确认实际 checkpoint 路径、服务采样参数和模型别名，无法核实就报阻塞，禁止改用其他模型。

## 2. 模型服务

优先复用已有、获准使用且适配的服务，无需启动新的模型。若没有现成服务，且已明确给本轮分配 4 张空闲逻辑卡和使用额度，允许在同一容器独立终端、同一工作目录运行以下已有命令。V6_DEVICES 必须来自已分配的四个逻辑卡号，逗号分隔。禁止自行抢卡。没有可用设备或额度时只做 prepare 并报告。该可选命令只适用默认本地 8000 端口和既定模型路径。

```bash
source /mnt/model/lientong/venv/bin/activate
bash experiments/v6/serve.sh
```

保留本次专用服务的日志，等就绪后在原执行终端继续。模型服务版本、参数或工具解析不兼容时停下，回传错误，不要换参数或自己实现适配器。

## 3. 运行实验

依次执行，确认上一条成功后再往下走。每个阶段的时限属于脚本保护，不能超过现场更小的分配额度。不要根据 G0/G1 成绩决定是否继续，只有脚本通过状态、服务就绪和可用预算决定执行。不要查看私有隐藏输入，不向任何模型提供留出反馈。

```bash
bash experiments/v6/execute.sh smoke
bash experiments/v6/execute.sh generate
bash experiments/v6/execute.sh evaluate
```

- smoke 含两个正负对照和一对 ReLU 正式会话。不得重取随机种子。完成后记录两个会话耗时、token 和原输入通过情况，按公开阶段实际用时和剩余资源确认能否继续。
- generate 完成时应有 return/freeze.json，n 为 96，冒烟两条已包含。若专用服务由你为本轮单独启动，在冻结后正常关闭该专用服务并记录耗时，已有共享服务保持不动。evaluate 仅需 KernelGYM，保留原环境变量。
- evaluate 结束检查 return/summary.json 与 return/outcomes.json，核对两臂 n 各 48。保留脚本原始 decision，禁止由此自动启动下一阶段。
- 服务中断后只允许在同一版本、同一配置、同一 WORK 和 V6_RUN 下恢复原阶段。已完成的会话和请求由脚本复用。不要重新 prepare。记录中断、未落盘请求和额外费用。若控制失败、哈希变化、供给不足、CLI 或 KernelGYM 协议不匹配，立即停止，不修代码，不自行重跑整批。

## 4. 回传

```bash
bash experiments/v6/execute.sh pack
ls -lh "$V6_RUN/return" "$V6_RUN/v6_return.tar.gz"
sha256sum "$V6_RUN/v6_return.tar.gz"
```

将 v6_return.tar.gz 放在上述输出目录等我取回。在你的回复里报告运行目录、归档路径和 SHA-256、完成阶段、模型及服务版本、时间与实际资源用量、每臂已完成数、脚本判定、异常和缺失。共享服务无法核算卡时就写 unavailable，不能用请求墙钟替代。若失败，给出失败命令和去敏错误末尾 50 行以及现有部分结果包。禁止回传私有候选源码、留出尺寸、完整调试日志、密钥或模型权重。到此结束。
