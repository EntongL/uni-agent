# level3/3_Gemm_BatchNorm_GELU_ReLU.py

- 主组 `v4_20261216T061828Z_b875eec.p2.04ece648-e00c-45fe-9762-b27e8e639098`
- 成员 `level3_3_Gemm_BatchNorm_GELU_ReLU-94aa3ce2ecb046cc845df02bb5f50403` / `level3_3_Gemm_BatchNorm_GELU_ReLU-259b11356afa47478fc5e16634e59eed`
- V4 状态 `ok` 
- 生产类 `both_fail` 分数 0.30000001192092896/0.0 优势 0.7071034908294678/-0.7071034908294678
- Dense 状态 A wrong/wrong B wrong/wrong
- Dense 优势 A [0.0, 0.0] B [0.0, 0.0]
- F3 优势 A [0.0, 0.0] B [0.0, 0.0]
- D_A= D_B= M_A= M_B= delta=0.04456763178063718 (pilot_GemmAddReLU_max_aa)
- 主因 `SAME_FAILURE` 辅助 `production_nonzero_to_dense_zero|production_decoy_flag|user_prompt_no_dynamic_marker` 可恢复 `no_should_not_force_rank`
- 证据级 `per_candidate_status` 锚点 `reference_published_anchor_ok_candidates_not_remeasured;contract_anchor_medium-0_in_performance_table`
- 用户提示动态标记 `False` 参考标记 ``

## 生产评估

- 成员0: correctness=False decoy=False speedup=0.0 violations=[] trials=(0 / 3)
- 成员1: correctness=False decoy=True speedup=0.0 violations=[{'call': 'torch.rsqrt', 'line': 141}, {'call': 'kernel 启动 3 次', 'line': 115}] trials=(0 / 3)

## 候选 × shape（会话 A）

| 成员 | 输入 | shape | seed | 状态 | max_error | log_speed | d_0_minus_1 |
|---:|---|---|---:|---|---:|---:|---:|
| 0 | small-0 | `[[8, 4096]]` | 1915168021 | wrong | 0.17526674270629883 |  |  |
| 0 | small-1 | `[[9, 4096]]` | 1915168022 | wrong | 0.15937066078186035 |  |  |
| 0 | small-2 | `[[7, 4096]]` | 1915168023 | wrong | 0.188798189163208 |  |  |
| 0 | small-3 | `[[16, 4096]]` | 1915168024 | wrong | 0.10532379150390625 |  |  |
| 0 | medium-0 | `[[32, 4096]]` | 1915168118 | wrong | 0.05747652053833008 |  |  |
| 0 | medium-1 | `[[33, 4096]]` | 1915168119 | wrong | 0.057961463928222656 |  |  |
| 0 | medium-2 | `[[31, 4096]]` | 1915168120 | wrong | 0.061998844146728516 |  |  |
| 0 | medium-3 | `[[49, 4096]]` | 1915168121 | wrong | 0.04041099548339844 |  |  |
| 0 | large-0 | `[[128, 4096]]` | 1915168215 | wrong | 0.017347335815429688 |  |  |
| 0 | large-1 | `[[129, 4096]]` | 1915168216 | wrong | 0.01636028289794922 |  |  |
| 0 | large-2 | `[[127, 4096]]` | 1915168217 | wrong | 0.019933700561523438 |  |  |
| 0 | large-3 | `[[145, 4096]]` | 1915168218 | wrong | 0.016426563262939453 |  |  |
| 1 | small-0 | `[[8, 4096]]` | 1915168021 | wrong | 4.995872497558594 |  |  |
| 1 | small-1 | `[[9, 4096]]` | 1915168022 | wrong | 4.24708366394043 |  |  |
| 1 | small-2 | `[[7, 4096]]` | 1915168023 | wrong | 5.122677803039551 |  |  |
| 1 | small-3 | `[[16, 4096]]` | 1915168024 | wrong | 2.860853910446167 |  |  |
| 1 | medium-0 | `[[32, 4096]]` | 1915168118 | wrong | 1.3733863830566406 |  |  |
| 1 | medium-1 | `[[33, 4096]]` | 1915168119 | wrong | 1.3712456226348877 |  |  |
| 1 | medium-2 | `[[31, 4096]]` | 1915168120 | wrong | 3.8022677898406982 |  |  |
| 1 | medium-3 | `[[49, 4096]]` | 1915168121 | wrong | 0.4840424060821533 |  |  |
| 1 | large-0 | `[[128, 4096]]` | 1915168215 | wrong | 4.692132949829102 |  |  |
| 1 | large-1 | `[[129, 4096]]` | 1915168216 | wrong | 4.37239933013916 |  |  |
| 1 | large-2 | `[[127, 4096]]` | 1915168217 | wrong | 0.08008861541748047 |  |  |
| 1 | large-3 | `[[145, 4096]]` | 1915168218 | wrong | 5.010625839233398 |  |  |

会话 B 的逐点表见同目录 JSON 与 `per_shape.csv`。种子与形状一一对应，二者混杂。

