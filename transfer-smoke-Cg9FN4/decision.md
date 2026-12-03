# T1 decision

- stage: T1 smoke（接线，不是迁移效果）
- run_id: `transfer-smoke-Cg9FN4`
- commit: `173ed31390553da141f1cfff6874f958dcae441e`
- model: `/SharePath/models/Qwen3.8-27B`，服务名 `Qwen3.8-27B`。vLLM 0.23.0 + vllm-ascend 把架构解析为 `Qwen3_5ForConditionalGeneration`。权重约 51.75 GiB，TP=2，逻辑设备 4 和 5（NPU 5 的两颗 die）。`--language-model-only`，`--generation-config vllm`，`max_model_len=16384`。
- frozen sampling，四臂相同：temperature 0.2，seed 71，max_tokens 4096，n=1。服务默认 `enable_thinking=false`。这个 checkpoint 默认会思考；若不关掉，4096 的输出预算会被思考占掉。该设置写在服务启动参数里，不进入某一臂的独有提示。
- evaluator: 正式终评是 KernelGYM `http://10.1.30.41:29001`（路由器，后端 `http://10.1.30.28:19001`），客户端仍是仓库里的 `kernelgym_client.py`。早先 `19001` 连不上，本机 `127.0.0.1:19011` 的结果已改名为 `evaluation.local.json`，不再作为终评。KernelGYM 的 `reference_runtime` / `kernel_runtime` 单位是毫秒，speedup 是二者之比；设备为 Ascend910_9382。请求带 `--correctness-trials 5 --performance-trials 100`。返回的 `metadata.correctness_trials` 写成 `(1 / 1)`。这两题按计划只作接线题，基线是 PyTorch eager。
- planned: 2 题 × 4 臂 × 1 种子 = 8 个首稿，然后独立终评。另有每题一个已知正确控制和一个故意错误控制。
- completed: 8/8 首稿，`finish_reason=stop`，非空，无 tool call。8/8 拿到终评。控制 4/4 返回。
- failed: 0 个协议失败，0 个传输失败。数值未通过的候选照实保留。
- tokens: 提示 15092，补全 5875，合计 20967。生成墙钟 2026-12-03T08:03:45Z–08:07:07Z（约 202 秒，两卡常驻）。终评墙钟 08:07:34Z–08:09:35Z（约 121 卡秒）。控制终评约 57 卡秒。模型加载另占两卡约 3 分钟，不计入这 8 次生成。
- prompt tokens（服务返回，与离线 tokenizer 一致）: row_center Z/A/B/C = 159/1483/2935/2927；gemm_row_scale Z/A/B/C = 180/1504/2956/2948。B 与 C 的相对差都是 0.27%，低于 2% 的预留上限。A 更短，因为只展示赢家。Z 无经验。
- decision: **T1 接线通过，可以进入 T2 的登记。** 正式终评来自 KernelGYM `10.1.30.41:29001`，墙钟 2026-12-03T08:22:57Z–08:31:33Z。这 8 次不计入迁移效果。源题经验来自已经看过的 P1，重放不能证明等卡秒。T2 的新源测量和留出题还没有做。
- raw: 本目录。`packs.json`，`jobs/requests.json`，每个 `jobs/<id>/{response,kernel_code.py,done,evaluation}.json`，`prompt_tokens.json`，`controls/`，`local_kernelgym/`。

## 控制

| 实现 | compiled | correctness | decoy | speedup vs eager | error_code |
|---|---|---|---|---:|---|
| row_center 正确 | true | true | false | 5.87 | — |
| row_center 故意抄输入 | true | false | false | — | RUNTIME_ERROR |
| gemm_row_scale 正确 | true | true | false | 2.03 | — |
| gemm_row_scale 去掉 scale | true | false | false | — | RUNTIME_ERROR |

KernelGYM 能分开正确实现和错误实现。

## 八个首稿

speedup 相对 PyTorch eager。门槛是首稿正确。这两题没有预注册的强基线。

| 题 | 臂 | 补全 token | code sha256 前 12 位 | compiled | correct | decoy | speedup |
|---|---|---:|---|---|---|---|---:|
| row_center | Z | 804 | ce147bcc49ea | true | true | false | 5.23 |
| row_center | A | 422 | 5a9356d54181 | true | true | false | 5.69 |
| row_center | B | 473 | 96e46c234331 | true | true | false | 4.38 |
| row_center | C | 467 | 9c95b16dce1e | true | true | false | 4.20 |
| gemm_row_scale | Z | 1473 | b1fd76fb75ae | true | false | false | — |
| gemm_row_scale | A | 733 | d3f377f9bb5e | true | true | false | 3.12 |
| gemm_row_scale | B | 757 | 49d6f279f251 | true | true | false | 3.15 |
| gemm_row_scale | C | 746 | 50b207b2b1cf | true | true | false | 3.10 |

配对：两题都是「B 与 C 都正确」。`gemm_row_scale` 的 Z 编译通过，但启动时 `coreDim=98304` 超过 65535，KernelGYM 记为 `RUNTIME_ERROR`。按计划，这 8 次不能当成迁移证据。源码没有改，只换了评测服务。

## 源题经验改了什么

Z 只有新题题面。A 给出 P1 里 GEMM 与 RMSNorm 各两个 shape 的最快正确实现。B 与 C 展示同一套实现；B 的额外 probe 是 GEMM `(1024,4096,4096)` 和 RMSNorm `(512,4096)`，C 的是 GEMM `M=32` 和 RMSNorm `(1,8192)`。选样种子 1704，与 T0 一致。

## 下一步

T2 要先冻结新的源模板、两条竞争规则和留出目标，再测量。P1 的 21 个 shape、这两道 smoke，以及用来排障的题不能进确认集。模型服务仍在 `http://127.0.0.1:18000/v1`，占着逻辑设备 4 和 5。
