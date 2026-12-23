# level1/24_Min_reduction_over_a_dimension.py

- 主组 `v4_20261216T061828Z_b875eec.p2.dc232f44-2661-48b0-b6db-b9c3de858675`
- 成员 `level1_24_Min_reduction_over_a_dimension-dc04a18722a047519b38874f3af9c3aa` / `level1_24_Min_reduction_over_a_dimension-4a84c1327a6843beb139b9cf51ae13be`
- V4 状态 `unresolved` f3_prefix_exceeds_frozen_budget
- 生产类 `both_fail` 分数 0.0/0.0 优势 0.0/0.0
- Dense 状态 A wrong/wrong B wrong/wrong
- Dense 优势 A [0.0, 0.0] B [0.0, 0.0]
- F3 优势 A  B 
- D_A= D_B= M_A= M_B= delta=0.037719988930849546 (pilot_Max_max_aa)
- 主因 `UNKNOWN` 辅助 `f3_prefix_exceeds_frozen_budget|production_decoy_flag|user_prompt_no_dynamic_marker|published_anchor_skipped_memory` 可恢复 `not_this_round`
- 证据级 `per_candidate_status` 锚点 `published_anchor_skipped_memory_guard`
- 用户提示动态标记 `False` 参考标记 ``

## 生产评估

- 成员0: correctness=False decoy=True speedup=0.0 violations=[{'call': 'for 循环', 'line': 45}, {'call': 'for 循环', 'line': 54}, {'call': 'for 循环', 'line': 61}, {'call': 'for 循环', 'line': 66}] trials=(0 / 3)
- 成员1: correctness=False decoy=False speedup=0.0 violations=[] trials=None

## 候选 × shape（会话 A）

| 成员 | 输入 | shape | seed | 状态 | max_error | log_speed | d_0_minus_1 |
|---:|---|---|---:|---|---:|---:|---:|
| 0 | small-0 | `[[8, 64, 32]]` | 1915117986 | wrong |  |  |  |
| 0 | small-1 | `[[8, 65, 32]]` | 1915117987 | wrong |  |  |  |
| 0 | small-2 | `[[8, 63, 32]]` | 1915117988 | wrong |  |  |  |
| 0 | small-3 | `[[8, 81, 32]]` | 1915117989 | wrong |  |  |  |
| 0 | medium-0 | `[[16, 256, 64]]` | 1915118083 | wrong |  |  |  |
| 0 | medium-1 | `[[16, 257, 64]]` | 1915118084 | wrong |  |  |  |
| 0 | medium-2 | `[[16, 255, 64]]` | 1915118085 | wrong |  |  |  |
| 0 | medium-3 | `[[16, 273, 64]]` | 1915118086 | wrong |  |  |  |
| 0 | large-0 | `[[32, 1024, 128]]` | 1915118180 | wrong |  |  |  |
| 0 | large-1 | `[[32, 1025, 128]]` | 1915118181 | wrong |  |  |  |
| 0 | large-2 | `[[32, 1023, 128]]` | 1915118182 | wrong |  |  |  |
| 0 | large-3 | `[[32, 1041, 128]]` | 1915118183 | wrong |  |  |  |
| 1 | small-0 | `[[8, 64, 32]]` | 1915117986 | wrong | 1.860237717628479 |  |  |
| 1 | small-1 | `[[8, 65, 32]]` | 1915117987 | wrong | 2.203777551651001 |  |  |
| 1 | small-2 | `[[8, 63, 32]]` | 1915117988 | wrong | 2.8796756267547607 |  |  |
| 1 | small-3 | `[[8, 81, 32]]` | 1915117989 | wrong | 1.6868139505386353 |  |  |
| 1 | medium-0 | `[[16, 256, 64]]` | 1915118083 | wrong | 1.9951584339141846 |  |  |
| 1 | medium-1 | `[[16, 257, 64]]` | 1915118084 | wrong | 2.507369041442871 |  |  |
| 1 | medium-2 | `[[16, 255, 64]]` | 1915118085 | wrong | 2.322173833847046 |  |  |
| 1 | medium-3 | `[[16, 273, 64]]` | 1915118086 | wrong | 2.0752553939819336 |  |  |
| 1 | large-0 | `[[32, 1024, 128]]` | 1915118180 | wrong | 2.13556170463562 |  |  |
| 1 | large-1 | `[[32, 1025, 128]]` | 1915118181 | wrong | 2.6434340476989746 |  |  |
| 1 | large-2 | `[[32, 1023, 128]]` | 1915118182 | wrong | 2.625657081604004 |  |  |
| 1 | large-3 | `[[32, 1041, 128]]` | 1915118183 | wrong | 2.4043736457824707 |  |  |

会话 B 的逐点表见同目录 JSON 与 `per_shape.csv`。种子与形状一一对应，二者混杂。

