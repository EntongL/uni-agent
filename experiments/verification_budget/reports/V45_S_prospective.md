# V4.5 S 前瞻小试

独立判定：`HOLD-S`。

历史结论保持不变：S `HOLD`，C `HOLD`，V4 `HOLD_REFERENCE`。本文件不改写 `gate.json`，不进入 C、J、V4 P3 或 RL。

受控目录：`/mnt/model/lientong/v4_runs/s_prospective_20261223T070000Z`。仓库公开摘要：`experiments/verification_budget/s_prospective/`。留出形状明细只放在受控 `eval_sealed/`，不进入仓库。

## 本轮停在哪里

S-P0 的离线登记已经做完：8 题、7 族、新动态合同、单公开示例、可见/留出切分哈希、预算估计和 CPU 参考检查。S-P1 / S-P2 没有启动。

阻塞有两条，都还在：

1. 没有本轮已核准的独立 NPU 卡号和卡时上限。
2. 本机 16 张 Ascend 910 逻辑芯片都被常驻 `VLLM::Worker_DP` 占用，每卡约 57 GB HBM。27B 生成若继续占满 16 卡，验证卡无法隔离。

因此没有做单题 smoke，没有生成 32 条候选，没有采集配对计时，也没有读取正式 NPUKernelBench 隐藏测试。新增卡时为 0。按第 7 节，无授权预算时只做离线准备和导出。

## S-P0 登记

选题种子 `20261223`。从合法训练语义组按族分层抽取，不看历史候选胜负。排除 3 道封存观察题，以及 HingeLoss（修订后的同形目标会改变发布的 rank-1 ±1 约定）。未使用正式 NPUKernelBench 测例或隐藏分布。

| 算子 | 族 | 公开示例 shape | 参考 CPU 检查 |
|---|---|---|---|
| `level3/4_Gemm_Add_ReLU.py` | gemm | `[160, 8192]`，K/N 固定 8192 | 通过 |
| `level1/8_Softmax.py` | softmax | `[48, 768]` | 通过 |
| `level1/22_Argmax_over_a_dimension.py` | reduce | `[16, 192, 48]` | 通过 |
| `level2/7_BatchNorm.py` | norm | `[4, 64, 12, 12]`，特征轴固定 | 通过 |
| `level1/29_HuberLoss.py` | loss | 预测与目标同形 `[48, 192]` | 通过 |
| `level1/26_cumprod.py` | scan | `[48, 768]`，扫描轴 1 | 通过 |
| `level1/2_ReLU.py` | elementwise | `[192, 3072]` | 通过 |
| `level1/5_Tanh.py` | elementwise | `[192, 3072]` | 通过 |

每题新合同写明可变轴、固定轴、联动、dtype/layout、初始化、精度和元素上限 67108864。向模型只提供合法域和一个公开示例。12 个新独立点按小/中/大分层，每层 2 个可见、2 个留出。公开示例固定为 `medium-0`，并保证不落入留出集。新 12 点与已查看的 V4 开发 12 点无 shape 交集。

冻结比较臂仍是 S0/S1/S2/S3，奖励固定为正确性优先、平均对数加速和 C0 硬门控。本轮没有改阈值，也没有改 decoy 规则。

预算估计（非正式核准）：生成最多 32 条最终会话，约 66 卡时；测量约 8 卡时；合计约 74 卡时。smoke 计入这 32 条之内。该数字只用于申请卡时，不是已批准额度。

## 逐题结果、成本和判定

| 题 | 候选会话 | S0/S1/S2/S3 | 留出全通过 | 成本 |
|---|---:|---|---|---|
| 上表 8 题 | 0 | 未测 | 未测 | 0 |

没有共同预算下的可判分母，不能计算留出全通过净增、性能遗憾或错误正优势。GO 门槛不适用。数据不足且卡时未核准，判定 `HOLD-S`，不是 STOP。

## 复现命令

```bash
# 任务 A：只读导出
python3 -B experiments/verification_budget/export_v45.py

# 任务 B：S-P0 离线登记。无空闲核准卡时会写 HOLD，不启动测量。
python3 -B experiments/verification_budget/s_prospective.py \
  --out /mnt/model/lientong/v4_runs/s_prospective_20261223T070000Z

python3 -m pytest -q tests/experiments/test_s_prospective.py
```

容器内请使用 `/mnt/model/lientong/venv/bin/python`，并设置 `PYTHONPATH` 为仓库根目录。

卡时和空闲卡到位后，下一条才是 1 题 1 组 smoke；smoke 只核对参考、遮挡、计费和配对键。smoke 通过前不跑其余 7 题。

## 最小补证清单

1. 书面核准本轮可用 NPU 编号、生成卡与验证卡的隔离方式，以及卡时上限（建议按上面的 74 卡时估计审批，而不是默认占满 16 卡）。
2. 给出空闲卡，或明确允许在不中断现有服务的前提下切出独立验证卡。当前 16 卡均被 vLLM 占用，不能直接开测。
3. 确认 27B 生成服务是否继续占用全部 16 卡。若生成与测量不能同时隔离，先给出可执行的分时方案。
4. 核准后从已登记的 8 题中取 1 题 1 组做 smoke；通过后再做 S-P1/P2，最多 32 条最终候选会话。

在此之前不扩大实验，不重跑历史 24 题，不进入 C/J、P3、梯度或 RL。

## 保持不变的状态

- V4 判定仍为 `HOLD_REFERENCE`，`gate.json` SHA-256 `b2af6d3d5b503d118aeabcf99bccdffd0e53a46071bbb92d68cb3787d19eb300`。
- 历史 S / C 仍为 `HOLD`。
- 本轮前瞻 S 独立判定为 `HOLD-S`。
